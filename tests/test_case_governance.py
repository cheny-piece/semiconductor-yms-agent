"""Closed-loop tests for YMS & FDC Case Memory governance (dedup, soft-delete, restore, KB search)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.agent.knowledge import search_knowledge_and_cases
from app.db.sqlite_store import YmsSqliteStore
from app.main import app


def _seed_analysis(store: YmsSqliteStore, analysis_id: str, summary: str) -> None:
    store.save_analysis(
        analysis_id=analysis_id,
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=80.2,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": summary,
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
            ],
            "eight_d_draft": {
                "d5_corrective_actions": ["更换聚焦环并收紧 PM 周期至 350h"]
            },
        },
        trace=[],
        usage={},
    )


def test_yms_case_dedup_revoke_and_restore_closed_loop(tmp_path: Path) -> None:
    db = tmp_path / "gov.db"
    store = YmsSqliteStore(db)

    _seed_analysis(store, "ANA-GOV-1", "ETCH-03/CH-B 聚焦环磨损导致边缘环失效")
    r1 = store.submit_review("ANA-GOV-1", decision="confirmed")
    assert r1["case_id"] is not None
    assert r1["merged"] is False

    # Confirming same (defect_pattern, step, tool, chamber) merges instead of duplicating
    _seed_analysis(store, "ANA-GOV-2", "ETCH-03/CH-B 再次触发聚焦环磨损边缘环失效")
    r2 = store.submit_review("ANA-GOV-2", decision="confirmed")
    assert r2["case_id"] == r1["case_id"]
    assert r2["merged"] is True

    active_list = store.list_verified_cases(status="active")
    assert len(active_list) == 1
    assert active_list[0]["hit_count"] == 2

    # Active case is retrievable by YMS Agent knowledge search
    hits_before = search_knowledge_and_cases("Edge-Ring ETCH-03 聚焦环", defect_type="Edge-Ring", sqlite_store=store, top_k=6)
    assert any(h["evidence_id"] == r1["case_id"] for h in hits_before)

    # Soft-delete (revoke) immediately excludes case from Agent retrieval (zero memory poisoning)
    revoked = store.revoke_verified_case(r1["case_id"], reason="误操作测试作废")
    assert revoked["status"] == "revoked"
    assert revoked["revoked_reason"] == "误操作测试作废"

    hits_after_revoke = search_knowledge_and_cases("Edge-Ring ETCH-03 聚焦环", defect_type="Edge-Ring", sqlite_store=store, top_k=6)
    assert all(h["evidence_id"] != r1["case_id"] for h in hits_after_revoke)
    assert len(store.list_verified_cases(status="revoked")) == 1

    # Restore brings the case back into active retrieval
    restored = store.restore_verified_case(r1["case_id"])
    assert restored["status"] == "active"
    hits_after_restore = search_knowledge_and_cases("Edge-Ring ETCH-03 聚焦环", defect_type="Edge-Ring", sqlite_store=store, top_k=6)
    assert any(h["evidence_id"] == r1["case_id"] for h in hits_after_restore)


def test_fdc_case_archive_lifecycle_and_manual_guard(tmp_path: Path) -> None:
    store = YmsSqliteStore(tmp_path / "fdc_gov.db")
    archived = store.archive_fdc_case(
        chunk_id="case-l2910-demo",
        title="历史确认案例 l2910 (bottom_rf)",
        subsystem="bottom_rf",
        body="### 异常现象\nRF 反射功率瞬态尖峰",
        reason="误操作沉淀",
    )
    assert archived["status"] == "revoked"
    assert len(store.list_revoked_fdc_cases()) == 1

    fetched = store.get_archived_fdc_case("case-l2910-demo")
    assert fetched is not None and "RF 反射功率" in fetched["body"]

    store.mark_fdc_case_restored("case-l2910-demo")
    assert len(store.list_revoked_fdc_cases()) == 0

    client = TestClient(app)
    # Built-in manual chunk cannot be revoked via FDC case revoke endpoint
    resp = client.post("/api/hub/fdc/cases/etch-vacuum-01/revoke", json={"reason": "test"})
    assert resp.status_code == 400

    # YMS knowledge search endpoint works for both English and Chinese domain terms ("聚焦环")
    kb_resp = client.get("/api/yms/knowledge/search?q=Edge-Ring")
    assert kb_resp.status_code == 200
    assert len(kb_resp.json()["results"]) >= 1

    cjk_resp = client.get("/api/yms/knowledge/search?q=聚焦环")
    assert cjk_resp.status_code == 200
    cjk_hits = cjk_resp.json()["results"]
    assert len(cjk_hits) >= 1
    assert any(h["evidence_id"] == "KB-01" for h in cjk_hits)
