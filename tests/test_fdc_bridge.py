from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.agent import graph as graph_mod
from app.agent import tools as tools_mod
from app.agent.tools import YmsToolExecutor, build_tool_schemas
from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import BASE_DIR, get_settings
from app.db.sqlite_store import YmsSqliteStore
from app.hub import fdc_client
from app.hub.fdc_client import (
    list_fdc_bridge_targets,
    query_fdc_equipment_async,
    query_fdc_equipment_sync,
    resolve_fdc_bridge_mapping,
)
import app.main as main_mod
from app.main import app


class _MockResponse:
    def __init__(self, payload, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_dynamic_registry_bridge_resolution_for_etch02_and_etch03(tmp_path) -> None:
    targets = list_fdc_bridge_targets()
    by_tool = {(t["step_id"], t["tool_id"]): t for t in targets}
    assert ("ETCH_MAIN", "ETCH-03") in by_tool
    assert ("ETCH_MAIN", "ETCH-02") in by_tool
    assert by_tool[("ETCH_MAIN", "ETCH-03")]["preferred_experiment"] == "l29"
    assert by_tool[("ETCH_MAIN", "ETCH-02")]["preferred_experiment"] == "l31"

    m02 = resolve_fdc_bridge_mapping(" etch_main ", "etch-02", "ch-a")
    assert m02 is not None
    assert m02["preferred_experiment"] == "l31"
    assert m02["tool_id"] == "ETCH-02"
    assert m02["chamber_id"] == "CH-A"
    assert m02["bridge_source"] == "agent_registry.json"

    m03 = resolve_fdc_bridge_mapping("ETCH_MAIN", "ETCH-03", "CH-B")
    assert m03 is not None
    assert m03["preferred_experiment"] == "l29"

    # Non-etching steps, unknown tools, and unsupported chambers must resolve to None
    assert resolve_fdc_bridge_mapping("CVD_OXIDE", "CVD-02", "CH-A") is None
    assert resolve_fdc_bridge_mapping("CMP_POLISH", "CMP-01", "PLATEN-2") is None
    assert resolve_fdc_bridge_mapping("LITHO_DUV", "SCAN-04", "STAGE-1") is None
    assert resolve_fdc_bridge_mapping("ETCH_MAIN", "ETCH-99", "CH-A") is None
    assert resolve_fdc_bridge_mapping("ETCH_MAIN", "ETCH-03", "CH-Z") is None

    # Custom registry with chamber_experiments override + missing registry graceful fallback
    custom_reg = tmp_path / "custom_registry.json"
    custom_reg.write_text(
        json.dumps(
            {
                "fdc_equipment_bridge": {
                    "ETCH_MAIN": {
                        "ETCH-02": {
                            "profile_id": "lam9600",
                            "machine_model": "LAM 9600 Custom",
                            "preferred_experiment": "l31",
                            "chambers": ["CH-A", "CH-B"],
                            "chamber_experiments": {"CH-B": "l33"},
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    custom_cfg = replace(get_settings(), registry_path=custom_reg)
    assert resolve_fdc_bridge_mapping("ETCH_MAIN", "ETCH-02", "CH-A", settings=custom_cfg)["preferred_experiment"] == "l31"
    assert resolve_fdc_bridge_mapping("ETCH_MAIN", "ETCH-02", "CH-B", settings=custom_cfg)["preferred_experiment"] == "l33"

    missing_cfg = replace(get_settings(), registry_path=tmp_path / "missing_registry.json")
    assert list_fdc_bridge_targets(settings=missing_cfg) == []
    assert resolve_fdc_bridge_mapping("ETCH_MAIN", "ETCH-03", "CH-B", settings=missing_cfg) is None


def test_fdc_query_scopes_experiments_matches_chamber_and_never_cross_leaks(monkeypatch) -> None:
    calls: list[tuple[str, dict | None]] = []

    class _FakeSyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def get(self, url: str, params=None):
            calls.append((url, params))
            if url.endswith("/api/alarms"):
                exp = (params or {}).get("experiment")
                if exp == "l31":
                    # Chamber-tagged alarms: CH-A has lower health_index than CH-B
                    return _MockResponse(
                        [
                            {
                                "wafer_id": "l3110",
                                "experiment": "l31",
                                "chamber_id": "CH-A",
                                "health_index": 12.0,
                                "top_variable": "He Press",
                                "subsystem": "temperature",
                            },
                            {
                                "wafer_id": "l3120",
                                "experiment": "l31",
                                "chamber_id": "CH-B",
                                "health_index": 34.5,
                                "top_variable": "Vat Valve",
                                "subsystem": "vacuum_pressure",
                            },
                        ]
                    )
                if exp == "l29":
                    # Only CH-A has an active alarm in l29
                    return _MockResponse(
                        [
                            {
                                "wafer_id": "l2915",
                                "experiment": "l29",
                                "chamber_id": "CH-A",
                                "health_index": 18.0,
                                "top_variable": "RF Tuner",
                                "subsystem": "rf_match",
                            }
                        ]
                    )
                raise AssertionError(f"Unexpected un-scoped /api/alarms call: params={params}")
            if url.endswith("/api/wafers/l3120"):
                return _MockResponse(
                    {
                        "top_contributors": [
                            {"variable": "Vat Valve", "subsystem": "vacuum_pressure", "step": 4, "z_score": 8.4, "shape": "step_shift"}
                        ],
                        "causal_analysis": {"likely_upstream_roots": ["vacuum_pressure"], "likely_downstream_symptoms": []},
                        "multivariate": {"t2": 48.2, "spe": 12.1, "is_mv_anomaly": True},
                        "plot_series": {
                            "Vat Valve": [{"time": 2.0, "value": 55.0, "ref": 45.0, "ref_std": 1.0}, {"time": 1.0, "value": 46.0, "ref": 45.0, "ref_std": 1.0}]
                        },
                    }
                )
            if url.endswith("/api/knowledge/cases"):
                return _MockResponse([{"chunk_id": "case-l31", "title": "Vat Valve drift"}])
            raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(fdc_client.httpx, "Client", _FakeSyncClient)

    # ETCH-02 / CH-B must resolve to l31 and precisely pick CH-B's l3120 (not CH-A's l3110)
    res_b = query_fdc_equipment_sync("ETCH_MAIN", "ETCH-02", "CH-B")
    assert res_b["connected"] is True
    assert res_b["status"] == "anomaly_detected"
    assert res_b["experiment"] == "l31"
    assert res_b["fdc_wafer_id"] == "l3120"
    assert res_b["alarm_match_mode"] == "chamber_exact"
    assert res_b["bridge_source"] == "agent_registry.json"
    assert res_b["sparklines"][0]["points"][0]["time"] == 1.0

    # ETCH-03 / CH-B when l29 only has CH-A alarms must return no_active_alarms (never hijack CH-A)
    res_03_b = query_fdc_equipment_sync("ETCH_MAIN", "ETCH-03", "CH-B")
    assert res_03_b["connected"] is True
    assert res_03_b["status"] == "no_active_alarms"
    assert res_03_b["experiment"] == "l29"
    assert res_03_b["alarm_match_mode"] == "chamber_no_alarm"

    # Non-etching step must make ZERO HTTP requests
    before_count = len(calls)
    res_cvd = query_fdc_equipment_sync("CVD_OXIDE", "CVD-02", "CH-A")
    assert res_cvd["connected"] is False
    assert res_cvd["status"] == "not_connected"
    assert len(calls) == before_count


def test_fdc_query_empty_l31_does_not_fallback_to_l29(monkeypatch) -> None:
    seen_params: list[dict | None] = []

    class _EmptyL31Client:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def get(self, url: str, params=None):
            seen_params.append(params)
            assert url.endswith("/api/alarms")
            assert params == {"experiment": "l31"}
            return _MockResponse([])

    monkeypatch.setattr(fdc_client.httpx, "Client", _EmptyL31Client)
    res = query_fdc_equipment_sync("ETCH_MAIN", "ETCH-02", "CH-A")
    assert seen_params == [{"experiment": "l31"}]
    assert res["connected"] is True
    assert res["status"] == "no_active_alarms"
    assert res["experiment"] == "l31"
    assert res["alarm_match_mode"] == "experiment_empty"


def test_tool_executor_blocks_non_etching_fdc_calls_and_contracts(tmp_path, monkeypatch) -> None:
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    sdb = YmsSqliteStore(tmp_path / "fdc_bridge_tools.db")
    rec = ddb.get_wafer_record("LOT-202612-02-W01")
    assert rec is not None

    invoked = False

    def _fail_if_called(*_args, **_kwargs):
        nonlocal invoked
        invoked = True
        raise AssertionError("query_fdc_equipment_sync must NOT be called for unmapped/non-etching steps")

    monkeypatch.setattr(tools_mod, "query_fdc_equipment_sync", _fail_if_called)

    executor = YmsToolExecutor(ddb, sdb, rec["wafer_id"], rec["feature_vec"])
    for bad_step, bad_tool, bad_ch in [
        ("CVD_OXIDE", "CVD-02", "CH-A"),
        ("CMP_POLISH", "CMP-01", "PLATEN-2"),
        ("LITHO_DUV", "SCAN-04", "STAGE-1"),
        ("ETCH_MAIN", "ETCH-99", "CH-A"),
        ("ETCH_MAIN", "ETCH-03", "CH-Z"),
    ]:
        blocked = executor.execute(
            "query_fdc_equipment_health",
            {"step_id": bad_step, "tool_id": bad_tool, "chamber_id": bad_ch},
        )
        assert blocked["ok"] is False
        assert blocked["connected"] is False
        assert blocked["error_type"] == "fdc_bridge_not_mapped"
        assert isinstance(blocked["supported_bridges"], list) and len(blocked["supported_bridges"]) >= 2

    assert invoked is False
    assert executor.fdc_counter == 0
    assert not any(eid.startswith("FDC-") for eid in executor.valid_evidence_ids)

    # Dynamic tool schema & frontend no_active_alarms rendering contract
    schemas = build_tool_schemas()
    fdc_schema = next(s for s in schemas if s["function"]["name"] == "query_fdc_equipment_health")
    desc = fdc_schema["function"]["description"]
    assert "ETCH-02" in desc and "l31" in desc
    assert "ETCH-03" in desc and "l29" in desc

    app_jsx = (Path(BASE_DIR) / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8")
    tool_summary_js = (Path(BASE_DIR) / "frontend" / "src" / "utils" / "toolCallSummary.js").read_text(encoding="utf-8")
    drawer_jsx = (Path(BASE_DIR) / "frontend" / "src" / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")
    assert "formatToolCallSummary" in app_jsx
    assert "no_active_alarms" in tool_summary_js
    assert "no_active_alarms" in drawer_jsx

    # Diagnostics API contract on non-etching step returns 200 connected=False without HTTP upstream
    client = TestClient(app)
    diag = client.get("/api/hub/fdc/diagnostics?step_id=CVD_OXIDE&tool_id=CVD-02&chamber_id=CH-A")
    assert diag.status_code == 200
    body = diag.json()
    assert body["connected"] is False
    assert body["status"] == "not_connected"
    assert body["bridge_source"] == "agent_registry.json"


def test_stream_yms_bridges_etch_and_blocks_non_etch_write_read_back(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "fdc_bridge_e2e.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")

    # 1) Etch lot wafer: user_context exposes matched_fdc_bridges (ETCH-03 -> l29), LLM gets FDC-01
    etch_rec = ddb.get_wafer_record("LOT-202612-01-W01")
    cvd_rec = ddb.get_wafer_record("LOT-202612-02-W01")
    assert etch_rec is not None and cvd_rec is not None

    monkeypatch.setattr(
        tools_mod,
        "query_fdc_equipment_sync",
        lambda step_id, tool_id, chamber_id="", settings=None: {
            "connected": True,
            "status": "anomaly_detected",
            "step_id": step_id,
            "tool_id": tool_id,
            "chamber_id": chamber_id,
            "experiment": "l29" if tool_id == "ETCH-03" else "l31",
            "alarm_match_mode": "chamber_exact",
            "bridge_source": "agent_registry.json",
            "fdc_wafer_id": "l2920",
            "health_index": 8.5,
            "top_variable": "Pressure",
            "primary_subsystem": "vacuum_pressure",
        },
    )

    seen_contexts: list[dict] = []

    def _run_mocked_stream(wafer_rec: dict, step_id: str, tool_id: str, chamber_id: str, expect_fdc: bool):
        turn = 0

        class _FakeResp:
            def __init__(self, msg: dict) -> None:
                self._msg = msg

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {"choices": [{"message": self._msg}], "usage": {"prompt_tokens": 30, "completion_tokens": 25, "total_tokens": 55}}

        class _FakeAsyncClient:
            def __init__(self, *args, **kwargs) -> None:
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def post(self, url: str, headers=None, json=None):
                nonlocal turn
                turn += 1
                if turn == 1:
                    user_msg = json["messages"][1]["content"]
                    ctx_json = json_loads(user_msg.split("：\n", 1)[1])
                    seen_contexts.append(ctx_json)
                    return _FakeResp(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc-fdc",
                                    "type": "function",
                                    "function": {
                                        "name": "query_fdc_equipment_health",
                                        "arguments": json_dumps({"step_id": step_id, "tool_id": tool_id, "chamber_id": chamber_id}),
                                    },
                                }
                            ],
                        }
                    )
                eids = ["STAT-01", "FDC-01"] if expect_fdc else ["STAT-01"]
                cited = ["ONNX-01", "STAT-01", "FDC-01"] if expect_fdc else ["ONNX-01", "STAT-01"]
                return _FakeResp(
                    {
                        "role": "assistant",
                        "content": json_dumps(
                            {
                                "defect_pattern": wafer_rec["true_pattern"],
                                "is_composite": False,
                                "severity": "high",
                                "executive_summary": f"{tool_id}/{chamber_id} 归因闭环。",
                                "root_cause_hypotheses": [
                                    {
                                        "step_id": step_id,
                                        "tool_id": tool_id,
                                        "chamber_id": chamber_id,
                                        "confidence": 0.92,
                                        "rationale": "Verified in test",
                                        "evidence_ids": eids,
                                    }
                                ],
                                "cited_evidence_ids": cited,
                                "eight_d_draft": {
                                    "d2_problem": "异常",
                                    "d3_containment": ["隔离"],
                                    "d4_root_cause": "腔室异常",
                                    "d5_corrective_actions": ["点检"],
                                    "d6_verification": ["复测"],
                                },
                            }
                        ),
                    }
                )

        def json_loads(s: str) -> dict:
            return json.loads(s)

        def json_dumps(obj: dict) -> str:
            return json.dumps(obj, ensure_ascii=False)

        monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
        cfg = replace(
            get_settings(),
            deepseek_api_key="test-key",
            vlm_api_key="",
            vision_vlm_enabled=False,
            sqlite_path=db_path,
            max_agent_steps=3,
        )

        async def _collect():
            evts = []
            async for ev in graph_mod.stream_yms_analysis(
                wafer_map=np.asarray(wafer_rec["wafer_map"], dtype=np.uint8),
                wafer_id=wafer_rec["wafer_id"],
                lot_id=wafer_rec["lot_id"],
                force_deep=True,
                settings=cfg,
                duckdb_store=ddb,
                sqlite_store=sdb,
            ):
                evts.append(ev)
            return evts

        return asyncio.run(_collect())

    etch_events = _run_mocked_stream(etch_rec, "ETCH_MAIN", "ETCH-03", "CH-B", expect_fdc=True)
    etch_tool = next(e["data"] for e in etch_events if e["event"] == "tool_call")
    assert etch_tool["result"]["ok"] is True
    assert etch_tool["result"]["evidence_id"] == "FDC-01"
    assert etch_tool["result"]["experiment"] == "l29"
    assert len(seen_contexts[0]["matched_fdc_bridges"]) >= 1
    assert seen_contexts[0]["matched_fdc_bridges"][0]["preferred_experiment"] == "l29"

    etch_done = next(e["data"] for e in etch_events if e["event"] == "done")
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)
    etch_read = client.get(f"/api/yms/analyses/{etch_done['analysis_id']}")
    assert etch_read.status_code == 200
    assert "FDC-01" in etch_read.json()["report"]["cited_evidence_ids"]

    # 2) Non-etching CVD wafer: matched_fdc_bridges is empty, invalid FDC call is intercepted
    cvd_events = _run_mocked_stream(cvd_rec, "CVD_OXIDE", "CVD-02", "CH-A", expect_fdc=False)
    cvd_tool = next(e["data"] for e in cvd_events if e["event"] == "tool_call")
    assert cvd_tool["result"]["ok"] is False
    assert cvd_tool["result"]["error_type"] == "fdc_bridge_not_mapped"
    assert seen_contexts[1]["matched_fdc_bridges"] == []

    cvd_done = next(e["data"] for e in cvd_events if e["event"] == "done")
    cvd_read = client.get(f"/api/yms/analyses/{cvd_done['analysis_id']}")
    assert cvd_read.status_code == 200
    assert cvd_read.json()["report"]["cited_evidence_ids"] == ["ONNX-01", "STAT-01"]


def test_async_fdc_probe_and_asyncified_routes_concurrency_and_errors(tmp_path, monkeypatch) -> None:
    import httpx

    calls: list[tuple[str, dict | None]] = []

    class _FakeAsyncFdcClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None):
            calls.append((url, params))
            if url.endswith("/api/alarms"):
                exp = (params or {}).get("experiment")
                if exp == "l31":
                    return _MockResponse(
                        [
                            {
                                "wafer_id": "l3120",
                                "experiment": "l31",
                                "chamber_id": "CH-B",
                                "health_index": 34.5,
                                "top_variable": "Vat Valve",
                                "subsystem": "vacuum_pressure",
                            }
                        ]
                    )
                if exp == "l29":
                    raise httpx.ReadTimeout("simulated FDC timeout")
                return _MockResponse([])
            if url.endswith("/api/wafers/l3120"):
                return _MockResponse(
                    {
                        "top_contributors": [
                            {"variable": "Vat Valve", "subsystem": "vacuum_pressure", "step": 4, "z_score": 8.4}
                        ],
                        "causal_analysis": {"likely_upstream_roots": ["vacuum_pressure"]},
                        "multivariate": {"t2": 48.2, "spe": 12.1, "is_mv_anomaly": True},
                        "plot_series": {"Vat Valve": [{"time": 2.0, "value": 55.0}, {"time": 1.0, "value": 46.0}]},
                    }
                )
            if url.endswith("/api/knowledge/cases"):
                return _MockResponse({"cases": [{"chunk_id": "case-l31", "title": "Vat Valve drift"}]})
            raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(fdc_client.httpx, "AsyncClient", _FakeAsyncFdcClient)

    # 1. Happy path async probe + /api/hub/fdc/diagnostics endpoint
    res_async = asyncio.run(query_fdc_equipment_async("ETCH_MAIN", "ETCH-02", "CH-B"))
    assert res_async["connected"] is True
    assert res_async["status"] == "anomaly_detected"
    assert res_async["fdc_wafer_id"] == "l3120"
    assert res_async["related_cases"][0]["chunk_id"] == "case-l31"
    assert res_async["sparklines"][0]["points"][0]["time"] == 1.0

    client = TestClient(app)
    diag_ok = client.get("/api/hub/fdc/diagnostics?step_id=ETCH_MAIN&tool_id=ETCH-02&chamber_id=CH-B")
    assert diag_ok.status_code == 200
    assert diag_ok.json()["fdc_wafer_id"] == "l3120"

    # 2. Negative: non-etching step makes ZERO HTTP requests; upstream timeout degrades gracefully
    before_calls = len(calls)
    diag_cvd = client.get("/api/hub/fdc/diagnostics?step_id=CVD_OXIDE&tool_id=CVD-02&chamber_id=CH-A")
    assert diag_cvd.status_code == 200
    assert diag_cvd.json()["status"] == "not_connected"
    assert len(calls) == before_calls

    diag_timeout = client.get("/api/hub/fdc/diagnostics?step_id=ETCH_MAIN&tool_id=ETCH-03&chamber_id=CH-B")
    assert diag_timeout.status_code == 200
    assert diag_timeout.json()["connected"] is False
    assert diag_timeout.json()["status"] == "fdc_unreachable"

    # 3. Verify all remaining DuckDB/SQLite/benchmark routes in app/main.py are async def
    for route in app.routes:
        path = getattr(route, "path", "")
        if path in {
            "/health",
            "/api/yms/lots",
            "/api/yms/lots/{lot_id}/wafers",
            "/api/yms/wafers/{wafer_id}",
            "/api/yms/analyses",
            "/api/yms/analyses/bad-cases.jsonl",
            "/api/yms/analyses/{analysis_id}",
            "/api/yms/analyses/{analysis_id}/review",
            "/api/yms/analyses/{analysis_id}/report.md",
            "/api/yms/cases/{case_id}/revoke",
            "/api/yms/cases/{case_id}/restore",
            "/api/yms/knowledge/search",
            "/api/hub/benchmarks",
            "/api/hub/fdc/diagnostics",
        }:
            assert asyncio.iscoroutinefunction(route.endpoint), f"Expected async endpoint for {path}"

    # 4. Concurrent AsyncClient requests across asyncified routes + 404/422 boundary paths
def test_asyncified_routes_concurrent_execution_and_404_boundaries(tmp_path, monkeypatch) -> None:
    import httpx

    sdb = YmsSqliteStore(tmp_path / "async_routes.db")
    cfg = replace(get_settings(), sqlite_path=tmp_path / "async_routes.db")
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)

    async def _run_db_routes():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            r_health, r_lots, r_wafers, r_detail, r_analyses, r_cases, r_kb, r_bench, r_404_lot, r_404_wafer, r_404_ana = (
                await asyncio.gather(
                    ac.get("/health"),
                    ac.get("/api/yms/lots"),
                    ac.get("/api/yms/lots/LOT-202612-01/wafers"),
                    ac.get("/api/yms/wafers/LOT-202612-01-W01"),
                    ac.get("/api/yms/analyses?limit=5"),
                    ac.get("/api/yms/cases?status=all"),
                    ac.get("/api/yms/knowledge/search?q=Edge-Ring"),
                    ac.get("/api/hub/benchmarks"),
                    ac.get("/api/yms/lots/LOT-MISSING/wafers"),
                    ac.get("/api/yms/wafers/WAFER-MISSING"),
                    ac.get("/api/yms/analyses/ANA-MISSING"),
                )
            )
            assert r_health.status_code == 200
            assert r_lots.status_code == 200 and len(r_lots.json()["lots"]) >= 1
            assert r_wafers.status_code == 200 and len(r_wafers.json()["wafers"]) >= 1
            assert r_detail.status_code == 200 and "routing" in r_detail.json()
            assert r_analyses.status_code == 200 and "summary" in r_analyses.json()
            assert r_cases.status_code == 200 and "active_count" in r_cases.json()
            assert r_kb.status_code == 200 and len(r_kb.json()["results"]) >= 1
            assert r_bench.status_code == 200
            assert r_404_lot.status_code == 404
            assert r_404_wafer.status_code == 404
            assert r_404_ana.status_code == 404

    asyncio.run(_run_db_routes())


def test_render_8d_markdown_embeds_fdc_sensors_pca_and_boundaries(tmp_path, monkeypatch) -> None:
    from app.agent.verifier import render_8d_markdown

    # 1. Boundary & negative paths: empty trace, blocked/unreachable FDC, non-numeric PCA values
    base_analysis = {
        "analysis_id": "YMS-8D-EMPTY",
        "wafer_id": "LOT-202612-01-W01",
        "lot_id": "LOT-202612-01",
        "final_pattern": "Edge-Ring",
        "yield_pct": 80.5,
        "vision_route": "onnx_only",
        "status": "pending_review",
        "created_at": "2026-12-24T12:00:00+00:00",
        "report": {
            "defect_pattern": "Edge-Ring",
            "executive_summary": "测试报告",
            "cited_evidence_ids": ["ONNX-01", "STAT-01"],
            "eight_d_draft": {
                "d2_problem": "边缘环良率偏低",
                "d3_containment": ["隔离腔室"],
                "d4_root_cause": "待排查",
                "d5_corrective_actions": ["点检"],
                "d6_verification": ["复测"],
            },
        },
        "trace": [],
    }
    md_empty = render_8d_markdown(base_analysis)
    assert "跨系统 FDC 设备证据摘要" not in md_empty

    # Unreachable & non-etch blocked calls must not fabricate sensor tables or crash
    md_degraded = render_8d_markdown(
        {
            **base_analysis,
            "trace": [
                {
                    "node": "tool_call",
                    "data": {
                        "tool": "query_fdc_equipment_health",
                        "result": {"ok": False, "connected": False, "status": "not_connected"},
                    },
                },
                {
                    "node": "tool_call",
                    "data": {
                        "tool": "query_fdc_equipment_health",
                        "result": {
                            "ok": True,
                            "connected": False,
                            "status": "fdc_unreachable",
                            "step_id": "ETCH_MAIN",
                            "tool_id": "ETCH-03",
                            "chamber_id": "CH-B",
                        },
                    },
                },
            ],
        }
    )
    assert "跨系统 FDC 设备证据摘要" in md_degraded
    assert "不可达或超时" in md_degraded
    assert "| 上游根因 |" not in md_degraded

    # 2. Happy path + Write -> Read-Back via /api/yms/analyses/{id}/report.md
    sdb = YmsSqliteStore(tmp_path / "fdc_8d_export.db")
    trace_with_fdc = [
        {
            "node": "tool_call",
            "data": {
                "step": 1,
                "tool": "query_fdc_equipment_health",
                "arguments": {"step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-B"},
                "result": {
                    "ok": True,
                    "connected": True,
                    "status": "anomaly_detected",
                    "evidence_id": "FDC-01",
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-02",
                    "chamber_id": "CH-B",
                    "machine_model": "LAM 9600",
                    "experiment": "l31",
                    "fdc_wafer_id": "l3120",
                    "health_index": 34.5,
                    "top_variable": "Vat|Valve",
                    "primary_subsystem": "vacuum_pressure",
                    "pca": {
                        "t2": 48.25,
                        "spe": 12.10,
                        "t2_threshold": 21.5,
                        "spe_threshold": 6.4,
                        "is_mv_anomaly": True,
                    },
                    "causal_summary": {
                        "likely_upstream_roots": ["vacuum_pressure"],
                        "likely_downstream_symptoms": ["rf_match"],
                    },
                    "root_cause_sensors": [
                        {
                            "variable": "Vat|Valve",
                            "subsystem": "vacuum_pressure",
                            "step": 4,
                            "max_z": 8.4,
                            "shape": "step_shift",
                            "shape_label": "阶跃漂移",
                            "role": "root",
                        }
                    ],
                    "downstream_sensors": [
                        {
                            "variable": "RF Tuner",
                            "subsystem": "rf_match",
                            "step": 5,
                            "max_z": "bad-z",
                            "shape": "spike",
                            "role": "symptom",
                        }
                    ],
                    "related_cases": [{"chunk_id": "case-l31", "title": "Vat Valve 漂移案例"}],
                },
            },
        },
        {
            "node": "tool_call",
            "data": {
                "step": 2,
                "tool": "query_fdc_equipment_health",
                "result": {
                    "ok": True,
                    "connected": True,
                    "status": "no_active_alarms",
                    "evidence_id": "FDC-02",
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-A",
                    "experiment": "l29",
                },
            },
        },
    ]
    sdb.save_analysis(
        analysis_id="YMS-8D-FDC-01",
        wafer_id="LOT-202612-03-W01",
        lot_id="LOT-202612-03",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=76.2,
        status="confirmed",
        report={
            **base_analysis["report"],
            "cited_evidence_ids": ["ONNX-01", "STAT-01", "FDC-01"],
        },
        trace=trace_with_fdc,
        usage={"llm_calls": 1},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)
    resp = client.get("/api/yms/analyses/YMS-8D-FDC-01/report.md")
    assert resp.status_code == 200
    md = resp.text
    assert "## 跨系统 FDC 设备证据摘要（YMS ↔ FDC）" in md
    assert "### FDC-01 · ETCH_MAIN / ETCH-02 / CH-B（LAM 9600）" in md
    assert "`l3120`" in md and "`l31`" in md and "`34.5`" in md
    assert "T² = `48.25` (阈值 21.50)" in md
    assert "SPE = `12.10` (阈值 6.40)" in md
    assert "多变量异常判定: `是`" in md
    assert "上游根因 `vacuum_pressure` -> 下游症状 `rf_match`" in md
    assert "| 上游根因 | Vat\\|Valve | vacuum_pressure | 4 | 8.40 | 阶跃漂移 |" in md
    assert "| 下游症状 | RF Tuner | rf_match | 5 | -- | spike |" in md
    assert "Vat Valve 漂移案例" in md
    assert "FDC-02 (ETCH_MAIN / ETCH-03 / CH-A)" in md


def test_fdc_client_all_alarm_selection_and_error_branches(tmp_path, monkeypatch) -> None:
    import httpx

    # 1. Config corruption, non-dict entries, and empty identifier boundaries
    bad_json_reg = tmp_path / "corrupt_registry.json"
    bad_json_reg.write_text("{not-json", encoding="utf-8")
    bad_cfg = replace(get_settings(), registry_path=bad_json_reg)
    assert list_fdc_bridge_targets(settings=bad_cfg) == []
    assert resolve_fdc_bridge_mapping("", "ETCH-03", "CH-A") is None
    assert resolve_fdc_bridge_mapping("ETCH_MAIN", "", "CH-A") is None
    assert resolve_fdc_bridge_mapping("ETCH_MAIN", "ETCH-03", "CH-A", settings=bad_cfg) is None

    weird_reg = tmp_path / "weird_registry.json"
    weird_reg.write_text(
        json.dumps(
            {
                "fdc_equipment_bridge": {
                    "BAD_STEP": "not-a-dict",
                    "ETCH_MAIN": {
                        "BAD_TOOL": ["not-a-dict"],
                        "ETCH-02": {
                            "profile_id": "lam9600",
                            "machine_model": "LAM 9600",
                            "preferred_experiment": "l31",
                            "chambers": ["CH-A", "CH-B", "CH-C"],
                            "chamber_wafer_map": {"CH-B": ["l3120"]},
                            "chamber_subsystems": {"CH-C": ["rf_match"]},
                        },
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    weird_cfg = replace(get_settings(), registry_path=weird_reg)
    targets = list_fdc_bridge_targets(settings=weird_cfg)
    assert len(targets) == 1 and targets[0]["tool_id"] == "ETCH-02"
    mapping = resolve_fdc_bridge_mapping("ETCH_MAIN", "ETCH-02", "CH-B", settings=weird_cfg)
    assert mapping is not None

    # 2. _select_alarm_for_chamber all branches
    assert fdc_client._select_alarm_for_chamber("not-a-list", "l31", "ETCH-02", "CH-A", mapping) == (None, "experiment_empty")
    assert fdc_client._select_alarm_for_chamber(
        ["bad-item", {"experiment": "l29", "wafer_id": "l2901"}, {"experiment": "l31", "tool_id": "ETCH-99", "wafer_id": "x"}],
        "l31",
        "ETCH-02",
        "CH-A",
        mapping,
    ) == (None, "experiment_empty")

    untagged_alarms = [
        {"wafer_id": "l3111", "experiment": "l31", "subsystem": "temperature"},
        {"wafer_id": "l3120", "experiment": "l31", "subsystem": "rf_match"},
    ]
    # No chamber -> tool_experiment_top
    top_no_ch, mode_no_ch = fdc_client._select_alarm_for_chamber(untagged_alarms, "l31", "ETCH-02", "", mapping)
    assert mode_no_ch == "tool_experiment_top" and top_no_ch["wafer_id"] == "l3111"
    # chamber_wafer_map match & miss
    top_prof, mode_prof = fdc_client._select_alarm_for_chamber(untagged_alarms, "l31", "ETCH-02", "CH-B", mapping)
    assert mode_prof == "chamber_profile_match" and top_prof["wafer_id"] == "l3120"
    assert fdc_client._select_alarm_for_chamber(
        [{"wafer_id": "l3199", "experiment": "l31"}], "l31", "ETCH-02", "CH-B", mapping
    ) == (None, "chamber_no_alarm")
    # chamber_subsystems match -> fallback untagged -> no untagged
    top_sub, mode_sub = fdc_client._select_alarm_for_chamber(untagged_alarms, "l31", "ETCH-02", "CH-C", mapping)
    assert mode_sub == "chamber_subsystem_match" and top_sub["wafer_id"] == "l3120"
    top_untag, mode_untag = fdc_client._select_alarm_for_chamber(
        [{"wafer_id": "l3101", "experiment": "l31"}], "l31", "ETCH-02", "CH-A", mapping
    )
    assert mode_untag == "experiment_top_alarm" and top_untag["wafer_id"] == "l3101"

    assert fdc_client._extract_cases_from_payload("unexpected") == []

    # 3. Sync & Async: cases fetch error tolerance, root/symptom split without upstream_subs, empty async alarms, sync ReadTimeout
    mode = "ok_without_causal_and_cases_fail"

    class _SyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def get(self, url: str, params=None):
            if mode == "timeout":
                raise httpx.ReadTimeout("sync fdc timeout")
            if url.endswith("/api/alarms"):
                return _MockResponse([{"wafer_id": "l3120", "experiment": "l31", "chamber_id": "CH-B", "health_index": 40.0}])
            if url.endswith("/api/wafers/l3120"):
                return _MockResponse(
                    {
                        "top_contributors": [
                            {"variable": "S1", "subsystem": "vacuum", "step": 1, "z_score": 5.0},
                            {"variable": "S2", "subsystem": "rf", "step": 2, "z_score": 4.0},
                            {"variable": "S3", "subsystem": "temp", "step": 3, "z_score": 3.0},
                        ],
                        "multivariate": {"t2": 20.0, "spe": 5.0, "is_mv_anomaly": False},
                    }
                )
            if url.endswith("/api/knowledge/cases"):
                raise RuntimeError("cases unavailable")
            raise AssertionError(url)

    class _AsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None):
            if mode == "async_empty":
                return _MockResponse([])
            if url.endswith("/api/alarms"):
                return _MockResponse([{"wafer_id": "l3120", "experiment": "l31", "chamber_id": "CH-B", "health_index": 40.0}])
            if url.endswith("/api/wafers/l3120"):
                return _MockResponse({"top_contributors": [{"variable": "S1", "z_score": 4.1}]})
            if url.endswith("/api/knowledge/cases"):
                raise RuntimeError("async cases unavailable")
            raise AssertionError(url)

    monkeypatch.setattr(fdc_client.httpx, "Client", _SyncClient)
    monkeypatch.setattr(fdc_client.httpx, "AsyncClient", _AsyncClient)

    sync_res = query_fdc_equipment_sync("ETCH_MAIN", "ETCH-02", "CH-B")
    assert sync_res["status"] == "anomaly_detected"
    assert len(sync_res["root_cause_sensors"]) == 2
    assert len(sync_res["downstream_sensors"]) == 1
    assert sync_res["related_cases"] == []

    async_cases_err = asyncio.run(query_fdc_equipment_async("ETCH_MAIN", "ETCH-02", "CH-B"))
    assert async_cases_err["status"] == "anomaly_detected"
    assert async_cases_err["related_cases"] == []

    mode = "async_empty"
    async_empty = asyncio.run(query_fdc_equipment_async("ETCH_MAIN", "ETCH-02", "CH-B"))
    assert async_empty["status"] == "no_active_alarms"
    assert async_empty["alarm_match_mode"] == "experiment_empty"

    mode = "timeout"
    sync_timeout = query_fdc_equipment_sync("ETCH_MAIN", "ETCH-02", "CH-B")
    assert sync_timeout["connected"] is False
    assert sync_timeout["status"] == "fdc_unreachable"


def test_round78_fdc_case_query_non_empty_and_related_cases_compaction(tmp_path, monkeypatch) -> None:
    # 1. Unit query builder: extracts sensor/subsystem/upstream root terms, falls back to tool/exp, empty when absent
    assert (
        fdc_client._build_fdc_case_query(
            {"top_variable": "Vat Valve", "subsystem": "vacuum_pressure"},
            detail={"causal_analysis": {"likely_upstream_roots": ["vacuum_pressure", "gas_flow"]}},
            tool_id="ETCH-02",
            exp_name="l31",
        )
        == "Vat Valve vacuum_pressure gas_flow"
    )
    assert fdc_client._build_fdc_case_query({}, detail={}, tool_id="ETCH-03", exp_name="l29") == "ETCH-03 l29"
    assert fdc_client._build_fdc_case_query(None, detail=None, tool_id="", exp_name="") == ""

    # 2. Live-like FDC mock: /api/knowledge/cases returns [] if q is blank (matching real :8001 behavior!)
    seen_case_queries: list[str] = []
    long_case_body = "BCl3 质量流量计漂移排查记录：" + ("检查阀门开度与腔室真空度曲线。" * 60)
    async_minimal_alarm = False

    def _cases_response(params: dict | None) -> _MockResponse:
        q_val = str((params or {}).get("q") or "")
        seen_case_queries.append(q_val)
        if not q_val.strip():
            return _MockResponse([])
        # Simulate real FDC case index: generic tool/exp query misses while sensor/subsystem query hits
        if not any(tok in q_val.lower() for tok in ("vat", "vacuum", "bcl3", "gas_flow")):
            return _MockResponse([])
        return _MockResponse(
            [
                "ignore-non-dict",
                {
                    "chunk_id": "case-vat-01",
                    "title": "Vat Valve 阶跃漂移根因案例",
                    "subsystem": "vacuum_pressure",
                    "body": long_case_body,
                    "score": 0.92,
                },
                {
                    "chunk_id": "case-vat-02",
                    "title": "真空腔室节流阀卡滞案例",
                    "subsystem": "vacuum_pressure",
                    "body": long_case_body,
                    "score": 0.85,
                },
                {
                    "chunk_id": "case-vat-03",
                    "title": "气体流量联动告警案例",
                    "subsystem": "gas_flow",
                    "body": long_case_body,
                    "score": 0.78,
                },
            ]
        )

    class _SyncCasesClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def get(self, url: str, params=None):
            if url.endswith("/api/alarms"):
                return _MockResponse(
                    [
                        {
                            "wafer_id": "l3120",
                            "experiment": "l31",
                            "chamber_id": "CH-B",
                            "health_index": 24.0,
                            "top_variable": "Vat Valve",
                            "subsystem": "vacuum_pressure",
                        }
                    ]
                )
            if url.endswith("/api/wafers/l3120"):
                return _MockResponse(
                    {
                        "top_contributors": [
                            {"variable": "Vat Valve", "subsystem": "vacuum_pressure", "step": 4, "z_score": 8.4},
                            {"variable": "Pressure", "subsystem": "vacuum_pressure", "step": 4, "z_score": 7.1},
                            {"variable": "RF Tuner", "subsystem": "rf_match", "step": 5, "z_score": 5.2},
                            {"variable": "Endpt A", "subsystem": "optical_oes", "step": 5, "z_score": 4.8},
                        ],
                        "causal_analysis": {
                            "likely_upstream_roots": ["vacuum_pressure"],
                            "likely_downstream_symptoms": ["rf_match", "optical_oes"],
                        },
                        "multivariate": {"t2": 48.2, "spe": 12.1, "is_mv_anomaly": True},
                    }
                )
            if url.endswith("/api/knowledge/cases"):
                return _cases_response(params)
            raise AssertionError(url)

    class _AsyncCasesClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None):
            if url.endswith("/api/alarms"):
                if async_minimal_alarm:
                    return _MockResponse([{"wafer_id": "l3120", "experiment": "l31", "chamber_id": "CH-B"}])
                return _MockResponse(
                    [
                        {
                            "wafer_id": "l3120",
                            "experiment": "l31",
                            "chamber_id": "CH-B",
                            "health_index": 24.0,
                            "top_variable": "Vat Valve",
                            "subsystem": "vacuum_pressure",
                        }
                    ]
                )
            if url.endswith("/api/wafers/l3120"):
                return _MockResponse(
                    {
                        "top_contributors": [
                            {"variable": "BCl3 Flow", "subsystem": "gas_flow", "step": 3, "z_score": 7.9},
                        ],
                        "causal_analysis": {"likely_upstream_roots": ["gas_flow"]},
                        "multivariate": {"t2": 36.0, "spe": 9.5, "is_mv_anomaly": True},
                    }
                )
            if url.endswith("/api/knowledge/cases"):
                return _cases_response(params)
            raise AssertionError(url)

    monkeypatch.setattr(fdc_client.httpx, "Client", _SyncCasesClient)
    monkeypatch.setattr(fdc_client.httpx, "AsyncClient", _AsyncCasesClient)

    sync_res = query_fdc_equipment_sync("ETCH_MAIN", "ETCH-02", "CH-B")
    assert sync_res["status"] == "anomaly_detected"
    assert len(sync_res["related_cases"]) == 3
    assert sync_res["related_cases"][0]["chunk_id"] == "case-vat-01"
    assert "Vat Valve" in seen_case_queries[-1] and "vacuum_pressure" in seen_case_queries[-1]

    async_res = asyncio.run(query_fdc_equipment_async("ETCH_MAIN", "ETCH-02", "CH-B"))
    assert len(async_res["related_cases"]) == 3
    assert "Vat Valve" in seen_case_queries[-1]

    # Boundary: minimal alarm without top_variable/subsystem still resolves query from wafer detail
    async_minimal_alarm = True
    async_min_res = asyncio.run(query_fdc_equipment_async("ETCH_MAIN", "ETCH-02", "CH-B"))
    assert len(async_min_res["related_cases"]) == 3
    assert "gas_flow" in seen_case_queries[-1] and "BCl3 Flow" in seen_case_queries[-1]

    # 3. LLM tool compaction & follow-up compaction bound bulky FDC related_cases without losing core signals
    fdc_payload = {"ok": True, "evidence_id": "FDC-01", **sync_res}
    formatted_str = graph_mod._format_tool_result_for_llm(fdc_payload, max_chars=1500)
    formatted_obj = json.loads(formatted_str)
    assert formatted_obj["evidence_id"] == "FDC-01"
    assert formatted_obj["pca"]["t2"] == 48.2
    assert formatted_obj["causal_summary"]["likely_upstream_roots"] == ["vacuum_pressure"]
    assert len(formatted_obj["related_cases"]) <= 3
    assert all(len(c.get("body", "")) <= 200 for c in formatted_obj["related_cases"])
    assert len(formatted_str) < len(json.dumps(fdc_payload, ensure_ascii=False))

    # 4. Write -> Read-Back: persisted FDC-01 related_cases appear in 8D report.md and keep SQL-01 intact in follow-up context
    sdb = YmsSqliteStore(tmp_path / "round78_fdc_cases.db")
    sdb.save_analysis(
        analysis_id="YMS-R78-FDC",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.4,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "ETCH-02 CH-B 真空阀漂移导致边缘环异常",
            "root_cause_hypotheses": [
                {
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-02",
                    "chamber_id": "CH-B",
                    "confidence": 0.93,
                    "rationale": "SQL-01 + FDC-01",
                    "evidence_ids": ["SQL-01", "FDC-01"],
                }
            ],
            "cited_evidence_ids": ["ONNX-01", "SQL-01", "FDC-01"],
            "eight_d_draft": {
                "d2_problem": "Edge-Ring 良率跌至 78.4%",
                "d3_containment": ["隔离 CH-B"],
                "d4_root_cause": "Vat Valve 漂移",
                "d5_corrective_actions": ["校准节流阀"],
                "d6_verification": ["控片验证"],
            },
        },
        trace=[
            {
                "node": "tool_call",
                "data": {
                    "tool": "run_readonly_sql",
                    "arguments": {"sql": "SELECT chamber_id, AVG(contact_res_ohm) FROM v_wat_metrics"},
                    "result": {"ok": True, "evidence_id": "SQL-01", "rows": [{"chamber_id": "CH-B", "avg_res": 49.1}]},
                },
            },
            {
                "node": "tool_call",
                "data": {
                    "tool": "query_fdc_equipment_health",
                    "arguments": {"step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-B"},
                    "result": fdc_payload,
                },
            },
        ],
        usage={"llm_calls": 2},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    client = TestClient(app)

    md_resp = client.get("/api/yms/analyses/YMS-R78-FDC/report.md")
    assert md_resp.status_code == 200
    assert "关联 FDC 历史案例" in md_resp.text
    assert "Vat Valve 阶跃漂移根因案例" in md_resp.text

    fu_ctx = json.loads(main_mod._build_followup_context(sdb.get_analysis("YMS-R78-FDC"), max_chars=4000))
    tool_eids = [t["result"].get("evidence_id") for t in fu_ctx["evidence_trace"]["tool_evidences"]]
    assert "SQL-01" in tool_eids and "FDC-01" in tool_eids
    fdc_te = next(t["result"] for t in fu_ctx["evidence_trace"]["tool_evidences"] if t["result"].get("evidence_id") == "FDC-01")
    assert all(len(c.get("body", "")) <= 220 for c in fdc_te["related_cases"])


def test_round92_p1_33_fdc_select_alarm_subsystem_miss_and_mixed_tagged_isolation(tmp_path, monkeypatch) -> None:
    """Round 92 (YMS-P1-33): block cross-chamber alarm leakage on chamber_subsystems miss,
    mixed tagged/untagged alarms, and other-chamber-claimed untagged alarms."""
    reg_path = tmp_path / "p1_33_registry.json"
    reg_path.write_text(
        json.dumps(
            {
                "fdc_equipment_bridge": {
                    "ETCH_MAIN": {
                        "ETCH-02": {
                            "profile_id": "lam9600",
                            "machine_model": "LAM 9600",
                            "preferred_experiment": "l31",
                            "chambers": ["CH-A", "CH-B", "CH-C"],
                            "chamber_wafer_map": {"CH-B": ["l3120"]},
                            "chamber_subsystems": {"CH-C": ["rf_match"]},
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = replace(get_settings(), registry_path=reg_path)
    mapping_c = resolve_fdc_bridge_mapping("ETCH_MAIN", "ETCH-02", "CH-C", settings=cfg)
    assert mapping_c is not None

    # 1. chamber_subsystems miss MUST return (None, "chamber_no_alarm") instead of leaking untagged[0]
    other_sub_alarms = [
        {"wafer_id": "l3111", "experiment": "l31", "subsystem": "temperature"},
        {"wafer_id": "l3112", "experiment": "l31", "subsystem": "vacuum_pressure"},
    ]
    assert fdc_client._select_alarm_for_chamber(other_sub_alarms, "l31", "ETCH-02", "CH-C", mapping_c) == (
        None,
        "chamber_no_alarm",
    )

    # 2. Mixed tagged + untagged alarms: explicitly tagged CH-A alarm MUST NEVER be hijacked by CH-B wafer map or CH-C subsystem map
    mixed_alarms = [
        {"wafer_id": "l3120", "experiment": "l31", "chamber_id": "CH-A", "subsystem": "rf_match"},
        {"wafer_id": "l3111", "experiment": "l31", "subsystem": "temperature"},
    ]
    hit_a, mode_a = fdc_client._select_alarm_for_chamber(mixed_alarms, "l31", "ETCH-02", "CH-A", mapping_c)
    assert mode_a == "chamber_exact" and hit_a is not None and hit_a["wafer_id"] == "l3120"
    assert fdc_client._select_alarm_for_chamber(mixed_alarms, "l31", "ETCH-02", "CH-B", mapping_c) == (
        None,
        "chamber_no_alarm",
    )
    assert fdc_client._select_alarm_for_chamber(mixed_alarms, "l31", "ETCH-02", "CH-C", mapping_c) == (
        None,
        "chamber_no_alarm",
    )

    # 3. Unmapped chamber CH-A MUST NOT steal untagged alarms explicitly claimed by CH-B/CH-C profiles,
    #    while still picking genuinely unclaimed untagged alarms
    only_claimed_untagged = [
        {"wafer_id": "l3120", "experiment": "l31", "subsystem": "temperature"},
        {"wafer_id": "l3130", "experiment": "l31", "subsystem": "rf_match"},
    ]
    assert fdc_client._select_alarm_for_chamber(only_claimed_untagged, "l31", "ETCH-02", "CH-A", mapping_c) == (
        None,
        "chamber_no_alarm",
    )
    with_unclaimed = only_claimed_untagged + [
        {"wafer_id": "l3199", "experiment": "l31", "subsystem": "gas_flow"},
    ]
    hit_unclaimed, mode_unclaimed = fdc_client._select_alarm_for_chamber(
        with_unclaimed, "l31", "ETCH-02", "CH-A", mapping_c
    )
    assert mode_unclaimed == "experiment_top_alarm" and hit_unclaimed is not None and hit_unclaimed["wafer_id"] == "l3199"

    # 4. E2E sync, async, and HTTP /api/hub/fdc/diagnostics contract with mixed & subsystem-miss payloads
    alarms_box = {"payload": mixed_alarms}

    class _SyncClient92:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def get(self, url: str, params=None):
            if url.endswith("/api/alarms"):
                return _MockResponse(alarms_box["payload"])
            if url.endswith("/api/wafers/l3130"):
                return _MockResponse(
                    {
                        "top_contributors": [{"variable": "RF Match", "subsystem": "rf_match", "step": 2, "z_score": 7.2}],
                        "causal_analysis": {"likely_upstream_roots": ["rf_match"]},
                        "multivariate": {"t2": 32.0, "spe": 8.5, "is_mv_anomaly": True},
                    }
                )
            if url.endswith("/api/knowledge/cases"):
                return _MockResponse([])
            raise AssertionError(url)

    class _AsyncClient92:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None):
            return _SyncClient92().get(url, params=params)

    monkeypatch.setattr(fdc_client.httpx, "Client", _SyncClient92)
    monkeypatch.setattr(fdc_client.httpx, "AsyncClient", _AsyncClient92)
    monkeypatch.setattr(fdc_client, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)

    res_sync_c = query_fdc_equipment_sync("ETCH_MAIN", "ETCH-02", "CH-C", settings=cfg)
    assert res_sync_c["connected"] is True
    assert res_sync_c["status"] == "no_active_alarms"
    assert res_sync_c["alarm_match_mode"] == "chamber_no_alarm"

    res_async_b = asyncio.run(query_fdc_equipment_async("ETCH_MAIN", "ETCH-02", "CH-B", settings=cfg))
    assert res_async_b["connected"] is True
    assert res_async_b["status"] == "no_active_alarms"
    assert res_async_b["alarm_match_mode"] == "chamber_no_alarm"

    client = TestClient(app)
    diag_miss = client.get("/api/hub/fdc/diagnostics?step_id=ETCH_MAIN&tool_id=ETCH-02&chamber_id=CH-C")
    assert diag_miss.status_code == 200
    assert diag_miss.json()["status"] == "no_active_alarms"
    assert diag_miss.json()["alarm_match_mode"] == "chamber_no_alarm"

    # Happy path: genuine untagged rf_match alarm matches CH-C cleanly
    alarms_box["payload"] = [{"wafer_id": "l3130", "experiment": "l31", "subsystem": "rf_match", "health_index": 29.0}]
    diag_hit = client.get("/api/hub/fdc/diagnostics?step_id=ETCH_MAIN&tool_id=ETCH-02&chamber_id=CH-C")
    assert diag_hit.status_code == 200
    assert diag_hit.json()["status"] == "anomaly_detected"
    assert diag_hit.json()["alarm_match_mode"] == "chamber_subsystem_match"
    assert diag_hit.json()["fdc_wafer_id"] == "l3130"


