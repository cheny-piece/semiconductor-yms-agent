from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.agent.graph import stream_yms_analysis
from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import Settings, get_settings
from app.db.sqlite_store import YmsSqliteStore
from app.main import app
from app.vision.synthetic import generate_synthetic_wafer


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base = get_settings().__dict__.copy()
    base["sqlite_path"] = tmp_path / "wf_test.db"
    base["deepseek_api_key"] = overrides.pop("deepseek_api_key", "sk-test-dummy")
    base["vlm_api_key"] = overrides.pop("vlm_api_key", "")
    base["vision_vlm_enabled"] = overrides.pop("vision_vlm_enabled", False)
    base.update(overrides)
    return Settings(**base)


def _valid_report_json(eids: list[str]) -> str:
    return json.dumps(
        {
            "defect_pattern": "Edge-Ring",
            "is_composite": False,
            "severity": "high",
            "executive_summary": "ETCH-03 CH-B 聚焦环磨损导致边缘环状失效，并获 FDC 压力异常佐证。",
            "root_cause_hypotheses": [
                {
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "confidence": 0.94,
                    "rationale": "Fisher 共性显著且 SQL 与 FDC-01 均证实该腔室异常。",
                    "evidence_ids": eids,
                }
            ],
            "cited_evidence_ids": ["ONNX-01", *eids],
            "eight_d_draft": {
                "d2_problem": "LOT-202612-01 边缘环良率异常。",
                "d3_containment": ["Hold ETCH-03 CH-B 在制批次"],
                "d4_root_cause": "聚焦环磨损与腔室压力瞬态尖峰叠加。",
                "d5_corrective_actions": ["更换 Focus Ring 并校准压力闭环"],
                "d6_verification": ["连续验证 2 批控片良率 >= 96%"],
            },
        },
        ensure_ascii=False,
    )


def _collect_stream(coro_gen: Any) -> list[dict[str, Any]]:
    async def _run() -> list[dict[str, Any]]:
        out = []
        async for evt in coro_gen:
            out.append(evt)
        return out

    return asyncio.run(_run())


def test_workflow_branch1_tool_use_sql_and_fdc_bridge(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    ddb = YmsDuckDBStore.from_settings(cfg)
    sdb = YmsSqliteStore(cfg.sqlite_path)
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    wm = np.asarray(rec["wafer_map"], dtype=np.uint8)

    call_idx = {"n": 0}

    async def _fake_deepseek(messages: Any, settings: Any, with_tools: bool = True, json_mode: bool = False) -> dict[str, Any]:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "tc_1",
                                    "type": "function",
                                    "function": {
                                        "name": "run_readonly_sql",
                                        "arguments": json.dumps(
                                            {
                                                "sql": "SELECT lot_id, AVG(yield_pct) AS y FROM v_wafer_summary WHERE lot_id='LOT-202612-01' GROUP BY lot_id",
                                                "purpose": "核对批次平均良率",
                                            }
                                        ),
                                    },
                                },
                                {
                                    "id": "tc_2",
                                    "type": "function",
                                    "function": {
                                        "name": "query_fdc_equipment_health",
                                        "arguments": json.dumps(
                                            {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
                                        ),
                                    },
                                },
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 80, "total_tokens": 580},
            }
        return {
            "choices": [{"message": {"role": "assistant", "content": _valid_report_json(["STAT-01", "SQL-01", "FDC-01"])}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 220, "total_tokens": 1120},
        }

    fake_fdc = {
        "connected": True,
        "status": "anomaly_detected",
        "fdc_wafer_id": "l2917",
        "health_index": 0.0,
        "top_variable": "Pressure",
        "root_cause_sensors": [{"variable": "Pressure", "max_z": 6.6}],
        "sparklines": [{"name": "Pressure", "points": [{"time": 10, "value": 1240}]}],
    }

    with patch("app.agent.graph._call_deepseek_chat", new=_fake_deepseek), patch(
        "app.agent.tools.query_fdc_equipment_sync", return_value=fake_fdc
    ):
        events = _collect_stream(
            stream_yms_analysis(wm, "LOT-202612-01-W01", "LOT-202612-01", settings=cfg, duckdb_store=ddb, sqlite_store=sdb)
        )

    ev_names = [e["event"] for e in events]
    assert "classify" in ev_names and "commonality" in ev_names and "done" in ev_names
    tool_events = [e["data"] for e in events if e["event"] == "tool_call"]
    assert len(tool_events) == 2
    assert all("elapsed_ms" in t for t in tool_events)

    done = next(e["data"] for e in events if e["event"] == "done")
    assert done["report"]["generation_mode"].startswith("deepseek_verified:")
    assert "FDC-01" in done["report"]["cited_evidence_ids"]
    assert "SQL-01" in done["report"]["cited_evidence_ids"]
    assert done["usage"]["estimated_cost_cny"] > 0


def test_workflow_branch2_verify_reflection_retry_recovers(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    ddb = YmsDuckDBStore.from_settings(cfg)
    sdb = YmsSqliteStore(cfg.sqlite_path)
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    wm = np.asarray(rec["wafer_map"], dtype=np.uint8)

    calls: list[bool] = []

    async def _fake_deepseek(messages: Any, settings: Any, with_tools: bool = True, json_mode: bool = False) -> dict[str, Any]:
        calls.append(json_mode)
        if len(calls) == 1:
            # First attempt returns fabricated evidence ID to trigger reflection retry
            return {
                "choices": [{"message": {"role": "assistant", "content": _valid_report_json(["FAKE-999"])}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 100, "total_tokens": 500},
            }
        return {
            "choices": [{"message": {"role": "assistant", "content": _valid_report_json(["STAT-01"])}}],
            "usage": {"prompt_tokens": 600, "completion_tokens": 150, "total_tokens": 750},
        }

    with patch("app.agent.graph._call_deepseek_chat", new=_fake_deepseek):
        events = _collect_stream(
            stream_yms_analysis(wm, "LOT-202612-01-W01", "LOT-202612-01", settings=cfg, duckdb_store=ddb, sqlite_store=sdb)
        )

    verify_events = [e["data"] for e in events if e["event"] == "verify"]
    assert len(verify_events) == 2
    assert verify_events[0]["passed"] is False
    assert verify_events[1]["passed"] is True
    assert calls[-1] is True  # Retry MUST enforce json_mode=True


def test_workflow_branch3_llm_timeout_degrades_safely(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    ddb = YmsDuckDBStore.from_settings(cfg)
    sdb = YmsSqliteStore(cfg.sqlite_path)
    rec = ddb.get_wafer_record("LOT-202612-02-W01")
    assert rec is not None
    wm = np.asarray(rec["wafer_map"], dtype=np.uint8)

    async def _boom(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise httpx.ReadTimeout("simulated upstream timeout")

    with patch("app.agent.graph._call_deepseek_chat", new=_boom):
        events = _collect_stream(
            stream_yms_analysis(wm, "LOT-202612-02-W01", "LOT-202612-02", settings=cfg, duckdb_store=ddb, sqlite_store=sdb)
        )

    done = next(e["data"] for e in events if e["event"] == "done")
    assert "deterministic_fallback:llm_runtime_error:ReadTimeout" in done["report"]["generation_mode"]
    assert done["report"]["root_cause_hypotheses"][0]["tool_id"] == "CVD-02"


def test_workflow_branch4_composite_vlm_route_event_and_evidence(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, vlm_api_key="sk-vlm-dummy", vision_vlm_enabled=True, deepseek_api_key="")
    ddb = YmsDuckDBStore.from_settings(cfg)
    sdb = YmsSqliteStore(cfg.sqlite_path)
    rec = ddb.get_wafer_record("LOT-202612-05-W01")
    assert rec is not None
    wm = np.asarray(rec["wafer_map"], dtype=np.uint8)

    fake_vlm = {
        "evidence_id": "VLM-01",
        "route": "vlm_reviewed",
        "model": "glm-4v-flash",
        "final_label": "Edge-Ring",
        "is_composite": True,
        "secondary_label": "Scratch",
        "visual_observation": "边缘呈环状红点并叠加斜向划痕。",
        "confidence": 0.9,
        "latency_ms": 1200.0,
        "usage": {"total_tokens": 420},
    }

    with patch("app.agent.graph.review_wafer_with_vlm", new=AsyncMock(return_value=fake_vlm)):
        events = _collect_stream(
            stream_yms_analysis(wm, "LOT-202612-05-W01", "LOT-202612-05", settings=cfg, duckdb_store=ddb, sqlite_store=sdb)
        )

    vlm_ev = next(e["data"] for e in events if e["event"] == "vlm_review")
    assert vlm_ev["route"] == "vlm_reviewed"
    done = next(e["data"] for e in events if e["event"] == "done")
    assert done["vision_route"] == "vlm_reviewed"
    assert "VLM-01" in done["report"]["cited_evidence_ids"]
    assert done["usage"]["vlm_calls"] == 1


def test_api_valid_csv_upload_e2e_and_followup_offline(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, deepseek_api_key="")
    rng = np.random.default_rng(11)
    wm = generate_synthetic_wafer("Edge-Ring", rng=rng, size=28)
    csv_text = "\n".join(",".join(str(int(v)) for v in row) for row in wm.tolist())

    with patch("app.main.get_settings", return_value=cfg), patch("app.db.sqlite_store.get_settings", return_value=cfg):
        client = TestClient(app)
        with client.stream(
            "POST",
            "/api/yms/analyses/stream",
            json={"csv_text": csv_text, "wafer_id": "UPLOAD-W99", "lot_id": "CUSTOM_UPLOAD"},
        ) as resp:
            assert resp.status_code == 200
            raw = "".join(resp.iter_text())

        done_line = [ln for ln in raw.splitlines() if ln.startswith("data:")][-1]
        done = json.loads(done_line[5:].strip())
        aid = done["analysis_id"]
        assert done["wafer_id"] == "UPLOAD-W99"

        # Read back persisted analysis & 8D report
        r_get = client.get(f"/api/yms/analyses/{aid}")
        assert r_get.status_code == 200
        assert r_get.json()["wafer_id"] == "UPLOAD-W99"

        r_md = client.get(f"/api/yms/analyses/{aid}/report.md")
        assert r_md.status_code == 200 and "# 8D" in r_md.text

        # Offline follow-up + 404 + empty validation
        r_fu = client.post(f"/api/yms/analyses/{aid}/followup", json={"question": "需要停机吗？"})
        assert r_fu.status_code == 200 and "离线追问回复" in r_fu.json()["answer"]
        assert client.post("/api/yms/analyses/NO-ID/followup", json={"question": "hi"}).status_code == 404
        assert client.post(f"/api/yms/analyses/{aid}/followup", json={"question": ""}).status_code == 422

        # Recent list & invalid review decision
        r_list = client.get("/api/yms/analyses")
        assert r_list.status_code == 200
        assert any(a["analysis_id"] == aid for a in r_list.json()["analyses"])
        assert client.post(f"/api/yms/analyses/{aid}/review", json={"decision": "invalid"}).status_code == 422
