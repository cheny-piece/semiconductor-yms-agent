from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.db.sqlite_store import YmsSqliteStore
from app.main import app


def _seed_sample_analysis(
    store: YmsSqliteStore,
    analysis_id: str,
    wafer_id: str = "LOT-202612-01-W01",
    lot_id: str = "LOT-202612-01",
    pattern: str = "Edge-Ring",
    status: str = "pending_review",
    vision_route: str = "onnx_only",
    yield_pct: float = 80.28,
) -> None:
    report = {
        "defect_pattern": pattern,
        "is_composite": False,
        "severity": "normal" if status == "fast_pass" else "high",
        "executive_summary": f"晶圆 {wafer_id} 检出 {pattern} 缺陷，嫌疑机台 ETCH-03/CH-B。",
        "root_cause_hypotheses": (
            []
            if status == "fast_pass"
            else [
                {
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "confidence": 0.91,
                    "rationale": "Fisher 共性显著",
                    "evidence_ids": ["ONNX-01", "STAT-01"],
                }
            ]
        ),
        "cited_evidence_ids": ["ONNX-01"] if status == "fast_pass" else ["ONNX-01", "STAT-01"],
        "eight_d_draft": {
            "d2_problem": "测试问题",
            "d3_containment": ["隔离批次"],
            "d4_root_cause": "聚焦环磨损",
            "d5_corrective_actions": ["更换 ETCH-03 CH-B 聚焦环并做 RF 校准"],
            "d6_verification": ["首片控片验证"],
        },
    }
    store.save_analysis(
        analysis_id=analysis_id,
        wafer_id=wafer_id,
        lot_id=lot_id,
        vision_route=vision_route,
        final_pattern=pattern,
        yield_pct=yield_pct,
        status=status,
        report=report,
        trace=[],
        usage={"llm_calls": 0 if status == "fast_pass" else 1, "total_tokens": 0 if status == "fast_pass" else 1200},
    )


def _patch_isolated_sqlite(monkeypatch, tmp_path: Path) -> YmsSqliteStore:
    db_path = tmp_path / "test_hitl.db"
    isolated_store = YmsSqliteStore(db_path)
    monkeypatch.setattr(YmsSqliteStore, "from_settings", classmethod(lambda cls, cfg=None: isolated_store))
    return isolated_store


def test_hitl_audit_empty_state_and_bad_cases_export(monkeypatch, tmp_path: Path) -> None:
    """Boundary & empty state: empty DB returns zeroed summary and empty JSONL."""
    _patch_isolated_sqlite(monkeypatch, tmp_path)
    client = TestClient(app)

    r = client.get("/api/yms/analyses")
    assert r.status_code == 200
    body = r.json()
    assert body["analyses"] == []
    summary = body["summary"]
    assert summary["total_analyses"] == 0
    assert summary["pending_count"] == 0
    assert summary["acceptance_rate_pct"] is None
    assert summary["fast_pass_rate_pct"] == 0.0
    assert summary["rejection_breakdown"] == []

    r_jsonl = client.get("/api/yms/analyses/bad-cases.jsonl")
    assert r_jsonl.status_code == 200
    assert r_jsonl.text == ""
    assert "application/x-ndjson" in r_jsonl.headers["content-type"]


def test_hitl_audit_write_readback_confirm_reject_and_contract(monkeypatch, tmp_path: Path) -> None:
    """Happy path + contract + Write->Read-Back for confirm/reject/filter/bad-cases export."""
    store = _patch_isolated_sqlite(monkeypatch, tmp_path)
    _seed_sample_analysis(store, "YMS-TEST-01", wafer_id="LOT-01-W01", pattern="Edge-Ring", status="pending_review")
    _seed_sample_analysis(store, "YMS-TEST-02", wafer_id="LOT-02-W01", pattern="Scratch", status="pending_review")
    _seed_sample_analysis(
        store,
        "YMS-TEST-03",
        wafer_id="LOT-06-W01",
        pattern="none",
        status="fast_pass",
        vision_route="onnx_fast_pass",
        yield_pct=97.1,
    )

    client = TestClient(app)

    # 1. Initial read-back & frontend-backend contract check
    r_init = client.get("/api/yms/analyses")
    assert r_init.status_code == 200
    data = r_init.json()
    assert data["summary"]["total_analyses"] == 3
    assert data["summary"]["pending_count"] == 2
    assert data["summary"]["fast_pass_count"] == 1
    assert data["summary"]["fast_pass_rate_pct"] == 33.3
    for row in data["analyses"]:
        for key in (
            "analysis_id",
            "wafer_id",
            "status",
            "executive_summary",
            "root_step",
            "root_tool",
            "root_chamber",
            "d5_actions",
            "cited_evidence_ids",
            "linked_case_id",
            "created_at",
        ):
            assert key in row

    # 2. Confirm YMS-TEST-01 -> read-back confirms linked_case_id & Case Memory
    r_conf = client.post("/api/yms/analyses/YMS-TEST-01/review", json={"decision": "confirmed"})
    assert r_conf.status_code == 200
    case_id = r_conf.json()["case_id"]
    assert case_id and case_id.startswith("CASE-")

    r_confirmed_list = client.get("/api/yms/analyses?status=confirmed")
    assert r_confirmed_list.status_code == 200
    confirmed_rows = r_confirmed_list.json()["analyses"]
    assert len(confirmed_rows) == 1
    assert confirmed_rows[0]["analysis_id"] == "YMS-TEST-01"
    assert confirmed_rows[0]["linked_case_id"] == case_id

    r_cases = client.get("/api/yms/cases?status=active")
    assert r_cases.status_code == 200
    assert any(c["case_id"] == case_id for c in r_cases.json()["cases"])

    # 3. Reject YMS-TEST-02 -> read-back verifies breakdown & JSONL export
    r_rej = client.post(
        "/api/yms/analyses/YMS-TEST-02/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判"},
    )
    assert r_rej.status_code == 200

    r_after = client.get("/api/yms/analyses?status=rejected")
    assert r_after.status_code == 200
    after_body = r_after.json()
    assert len(after_body["analyses"]) == 1
    assert after_body["analyses"][0]["rejection_reason"] == "视觉误判"
    assert after_body["summary"]["confirmed_count"] == 1
    assert after_body["summary"]["rejected_count"] == 1
    assert after_body["summary"]["acceptance_rate_pct"] == 50.0
    assert after_body["summary"]["rejection_breakdown"] == [{"reason": "视觉误判", "count": 1}]

    r_jsonl = client.get("/api/yms/analyses/bad-cases.jsonl")
    assert r_jsonl.status_code == 200
    lines = [ln for ln in r_jsonl.text.splitlines() if ln.strip()]
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["analysis_id"] == "YMS-TEST-02"
    assert parsed["predicted_pattern"] == "Scratch"
    assert parsed["rejection_reason"] == "视觉误判"


def test_hitl_audit_negative_paths(monkeypatch, tmp_path: Path) -> None:
    """Negative paths: invalid status filter falls back cleanly; missing ID 404; bad decision 422."""
    store = _patch_isolated_sqlite(monkeypatch, tmp_path)
    _seed_sample_analysis(store, "YMS-NEG-01", status="fast_pass", pattern="none")
    client = TestClient(app)

    r_invalid_status = client.get("/api/yms/analyses?status=nonexistent_status")
    assert r_invalid_status.status_code == 200
    assert len(r_invalid_status.json()["analyses"]) == 1

    r_404 = client.post("/api/yms/analyses/YMS-DOES-NOT-EXIST/review", json={"decision": "confirmed"})
    assert r_404.status_code == 404

    r_422 = client.post("/api/yms/analyses/YMS-NEG-01/review", json={"decision": "invalid_choice"})
    assert r_422.status_code == 422
