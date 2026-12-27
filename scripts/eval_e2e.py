from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from app.agent.graph import stream_yms_analysis
from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import BASE_DIR, Settings, get_settings
from app.db.sqlite_store import YmsSqliteStore
from app.http_pool import close_shared_async_clients, close_shared_sync_client

E2E_CASES: list[dict[str, Any]] = [
    {"wafer_id": "LOT-202612-01-W01", "expected_tool": "ETCH-03", "expected_chamber": "CH-B", "expect_fast_pass": False, "expect_vlm": False},
    {"wafer_id": "LOT-202612-02-W01", "expected_tool": "CVD-02", "expected_chamber": "CH-A", "expect_fast_pass": False, "expect_vlm": False},
    {"wafer_id": "LOT-202612-03-W01", "expected_tool": "CMP-01", "expected_chamber": "PLATEN-2", "expect_fast_pass": False, "expect_vlm": False},
    {"wafer_id": "LOT-202612-04-W01", "expected_tool": "SCAN-04", "expected_chamber": "STAGE-1", "expect_fast_pass": False, "expect_vlm": False},
    {"wafer_id": "LOT-202612-05-W01", "expected_tool": "ETCH-03", "expected_chamber": "CH-B", "expect_fast_pass": False, "expect_vlm": True},
    {"wafer_id": "LOT-202612-06-W01", "expected_tool": None, "expected_chamber": None, "expect_fast_pass": True, "expect_vlm": False},
]


async def run_e2e_eval(
    *,
    settings: Settings | None = None,
    duckdb_store: YmsDuckDBStore | None = None,
    sqlite_store: YmsSqliteStore | None = None,
    write_report: bool = True,
    output_path: Path | None = None,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    ddb = duckdb_store or YmsDuckDBStore.from_settings(cfg)

    details: list[dict[str, Any]] = []
    passed_root = 0
    zero_hallucination = 0
    llm_cases = 0
    llm_verified_cases = 0
    verifier_evaluated_cases = 0
    fallback_cases = 0
    fast_pass_hits = 0
    vlm_route_hits = 0
    latencies: list[float] = []

    with ExitStack() as stack:
        if sqlite_store is None:
            tmp_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="yms_eval_e2e_"))
            isolated_db = Path(tmp_dir) / "eval_e2e.db"
            cfg = replace(cfg, sqlite_path=isolated_db)
            sdb = YmsSqliteStore(isolated_db)
        else:
            sdb = sqlite_store

        try:
            for case in E2E_CASES:
                rec = ddb.get_wafer_record(case["wafer_id"])
                if rec is None:
                    raise RuntimeError(f"Wafer {case['wafer_id']} not found in DuckDB.")
                wm = np.asarray(rec["wafer_map"], dtype=np.uint8)
                done_payload: dict[str, Any] | None = None
                verify_event_seen = False
                last_verify_passed: bool | None = None
                tool_count = 0

                async for evt in stream_yms_analysis(
                    wafer_map=wm,
                    wafer_id=rec["wafer_id"],
                    lot_id=rec["lot_id"],
                    settings=cfg,
                    duckdb_store=ddb,
                    sqlite_store=sdb,
                ):
                    if evt["event"] == "tool_call":
                        tool_count += 1
                    elif evt["event"] == "verify":
                        verify_event_seen = True
                        last_verify_passed = bool((evt.get("data") or {}).get("passed"))
                    elif evt["event"] == "done":
                        done_payload = evt["data"]

                if done_payload is None:
                    raise RuntimeError(f"Missing done event for wafer {case['wafer_id']}.")
                rep = done_payload["report"]
                route = done_payload["vision_route"]
                usage = done_payload["usage"]
                gen_mode = str(rep.get("generation_mode") or "")
                latencies.append(float(usage.get("total_latency_ms") or 0.0))

                hyps = rep.get("root_cause_hypotheses") or []
                top_tools = [(h.get("tool_id"), h.get("chamber_id")) for h in hyps]

                is_fallback = gen_mode.startswith("deterministic_fallback")
                if is_fallback:
                    fallback_cases += 1
                if verify_event_seen:
                    verifier_evaluated_cases += 1

                if case["expect_fast_pass"]:
                    root_ok = (
                        route == "onnx_fast_pass"
                        and gen_mode == "zero_token_fast_pass"
                        and usage.get("total_tokens", 0) == 0
                        and not hyps
                    )
                    if root_ok:
                        fast_pass_hits += 1
                    # 0-token normal-wafer fast path intentionally bypasses LLM & verifier
                    citation_verified = root_ok
                else:
                    llm_cases += 1
                    root_ok = (case["expected_tool"], case["expected_chamber"]) in top_tools
                    # Require an explicit passing verifier event and non-fallback LLM report
                    citation_verified = bool(
                        verify_event_seen and last_verify_passed is True and not is_fallback
                    )
                    if citation_verified:
                        llm_verified_cases += 1

                if root_ok:
                    passed_root += 1
                if citation_verified:
                    zero_hallucination += 1
                if case["expect_vlm"] and route == "vlm_reviewed":
                    vlm_route_hits += 1

                details.append(
                    {
                        "wafer_id": case["wafer_id"],
                        "vision_route": route,
                        "generation_mode": gen_mode or None,
                        "root_cause_hit": root_ok,
                        "citation_verified": citation_verified,
                        "verifier_triggered": verify_event_seen,
                        "fallback_used": is_fallback,
                        "tool_calls": tool_count,
                        "tokens": usage.get("total_tokens", 0),
                        "latency_ms": usage.get("total_latency_ms", 0.0),
                    }
                )
        finally:
            await close_shared_async_clients()
            close_shared_sync_client()

    report = {
        "eval_name": "L4_end_to_end_regression",
        "total_cases": len(E2E_CASES),
        "root_cause_hit_rate": round(passed_root / len(E2E_CASES), 4),
        "zero_hallucination_rate": round(zero_hallucination / len(E2E_CASES), 4),
        "llm_zero_hallucination_rate": round(llm_verified_cases / llm_cases, 4) if llm_cases else None,
        "verifier_evaluated_cases": verifier_evaluated_cases,
        "fallback_cases": fallback_cases,
        "fast_pass_0token_verified": fast_pass_hits == 1,
        "composite_vlm_route_verified": vlm_route_hits == 1,
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 1) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
        "details": details,
    }
    if write_report:
        out_path = output_path or (BASE_DIR / "reports" / "eval_e2e.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(asyncio.run(run_e2e_eval()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
