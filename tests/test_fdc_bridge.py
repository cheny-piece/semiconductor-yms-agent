from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from pathlib import Path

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
    drawer_jsx = (Path(BASE_DIR) / "frontend" / "src" / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")
    assert "no_active_alarms" in app_jsx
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

        monkeypatch.setattr(graph_mod.httpx, "AsyncClient", _FakeAsyncClient)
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
