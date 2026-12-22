from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np

from app.agent.graph import stream_yms_analysis
from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import BASE_DIR, get_settings
from app.db.sqlite_store import YmsSqliteStore

E2E_CASES: list[dict[str, Any]] = [
    {"wafer_id": "LOT-202612-01-W01", "expected_tool": "ETCH-03", "expected_chamber": "CH-B", "expect_fast_pass": False, "expect_vlm": False},
    {"wafer_id": "LOT-202612-02-W01", "expected_tool": "CVD-02", "expected_chamber": "CH-A", "expect_fast_pass": False, "expect_vlm": False},
    {"wafer_id": "LOT-202612-03-W01", "expected_tool": "CMP-01", "expected_chamber": "PLATEN-2", "expect_fast_pass": False, "expect_vlm": False},
    {"wafer_id": "LOT-202612-04-W01", "expected_tool": "SCAN-04", "expected_chamber": "STAGE-1", "expect_fast_pass": False, "expect_vlm": False},
    {"wafer_id": "LOT-202612-05-W01", "expected_tool": "ETCH-03", "expected_chamber": "CH-B", "expect_fast_pass": False, "expect_vlm": True},
    {"wafer_id": "LOT-202612-06-W01", "expected_tool": None, "expected_chamber": None, "expect_fast_pass": True, "expect_vlm": False},
]


async def run_e2e_eval() -> dict[str, Any]:
    cfg = get_settings()
    ddb = YmsDuckDBStore.from_settings(cfg)
    sdb = YmsSqliteStore.from_settings(cfg)

    details: list[dict[str, Any]] = []
    passed_root = 0
    zero_hallucination = 0
    fast_pass_hits = 0
    vlm_route_hits = 0
    latencies: list[float] = []

    for case in E2E_CASES:
        rec = ddb.get_wafer_record(case["wafer_id"])
        assert rec is not None
        wm = np.asarray(rec["wafer_map"], dtype=np.uint8)
        done_payload: dict[str, Any] | None = None
        verify_passed = True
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
                verify_passed = bool(evt["data"].get("passed"))
            elif evt["event"] == "done":
                done_payload = evt["data"]

        assert done_payload is not None
        rep = done_payload["report"]
        route = done_payload["vision_route"]
        usage = done_payload["usage"]
        latencies.append(float(usage.get("total_latency_ms") or 0.0))

        hyps = rep.get("root_cause_hypotheses") or []
        top_tools = [(h.get("tool_id"), h.get("chamber_id")) for h in hyps]

        if case["expect_fast_pass"]:
            root_ok = route == "onnx_fast_pass" and usage.get("total_tokens", 0) == 0
            if root_ok:
                fast_pass_hits += 1
        else:
            root_ok = (case["expected_tool"], case["expected_chamber"]) in top_tools

        if root_ok:
            passed_root += 1
        if verify_passed:
            zero_hallucination += 1
        if case["expect_vlm"] and route == "vlm_reviewed":
            vlm_route_hits += 1

        details.append(
            {
                "wafer_id": case["wafer_id"],
                "vision_route": route,
                "generation_mode": rep.get("generation_mode"),
                "root_cause_hit": root_ok,
                "citation_verified": verify_passed,
                "tool_calls": tool_count,
                "tokens": usage.get("total_tokens", 0),
                "latency_ms": usage.get("total_latency_ms", 0.0),
            }
        )

    report = {
        "eval_name": "L4_end_to_end_regression",
        "total_cases": len(E2E_CASES),
        "root_cause_hit_rate": round(passed_root / len(E2E_CASES), 4),
        "zero_hallucination_rate": round(zero_hallucination / len(E2E_CASES), 4),
        "fast_pass_0token_verified": fast_pass_hits == 1,
        "composite_vlm_route_verified": vlm_route_hits == 1,
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 1),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1),
        "details": details,
    }
    out_path = BASE_DIR / "reports" / "eval_e2e.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(asyncio.run(run_e2e_eval()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
