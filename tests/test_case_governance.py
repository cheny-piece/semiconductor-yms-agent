"""Closed-loop tests for YMS & FDC Case Memory governance (dedup, soft-delete, restore, KB search)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent.knowledge import search_knowledge_and_cases
from app.db.sqlite_store import ReviewStateError, YmsSqliteStore
import app.main as main_mod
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


def test_rejecting_confirmed_analysis_revokes_or_decrements_case_and_blocks_fast_pass_tampering(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "p1_17_gov.db"
    store = YmsSqliteStore(db_path)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)
    client = TestClient(app)

    # 1. Happy path + Write -> Read-Back: confirm -> reject auto-revokes sole CASE-* (zero RAG memory poisoning)
    _seed_analysis(store, "ANA-FLIP-1", "ETCH-03/CH-B 聚焦环磨损导致边缘环失效")
    r_conf = client.post("/api/yms/analyses/ANA-FLIP-1/review", json={"decision": "confirmed"})
    assert r_conf.status_code == 200
    conf_body = r_conf.json()
    case_id = conf_body["case_id"]
    assert case_id and conf_body["revoked_case_ids"] == []

    hits_confirmed = search_knowledge_and_cases(
        "Edge-Ring ETCH-03 聚焦环",
        defect_type="Edge-Ring",
        sqlite_store=store,
        top_k=8,
        include_pitfalls=True,
    )
    assert any(h["evidence_id"] == case_id for h in hits_confirmed)
    assert all(h["source"] != "rejected_pitfall" for h in hits_confirmed)

    r_rej = client.post(
        "/api/yms/analyses/ANA-FLIP-1/review",
        json={"decision": "rejected", "rejection_reason": "归因机台错误", "reviewer_note": "实为 CMP 引起"},
    )
    assert r_rej.status_code == 200
    rej_body = r_rej.json()
    assert rej_body["status"] == "rejected"
    assert rej_body["case_id"] is None
    assert rej_body["revoked_case_ids"] == [case_id]

    cases_after_rej = client.get("/api/yms/cases?status=all").json()
    assert cases_after_rej["active_count"] == 0
    assert cases_after_rej["revoked_count"] == 1
    assert cases_after_rej["cases"][0]["status"] == "revoked"
    assert "ANA-FLIP-1" in (cases_after_rej["cases"][0]["revoked_reason"] or "")

    # Rejected analysis must not advertise stale linked_case_id
    recent_rej = client.get("/api/yms/analyses?status=rejected").json()["analyses"]
    assert any(a["analysis_id"] == "ANA-FLIP-1" and a["linked_case_id"] is None for a in recent_rej)

    # RAG retrieval now returns PITFALL-* and NEVER the revoked CASE-*
    hits_rejected = search_knowledge_and_cases(
        "Edge-Ring ETCH-03 聚焦环",
        defect_type="Edge-Ring",
        sqlite_store=store,
        top_k=8,
        include_pitfalls=True,
    )
    assert all(h["evidence_id"] != case_id for h in hits_rejected)
    assert any(h["evidence_id"] == "PITFALL-ANA-FLIP-1" for h in hits_rejected)

    # Re-confirming restores the previously revoked CASE-* cleanly without duplicate orphan rows
    r_reconf = client.post("/api/yms/analyses/ANA-FLIP-1/review", json={"decision": "confirmed"})
    assert r_reconf.status_code == 200
    assert r_reconf.json()["case_id"] == case_id
    cases_after_reconf = client.get("/api/yms/cases?status=all").json()
    assert cases_after_reconf["active_count"] == 1
    assert cases_after_reconf["revoked_count"] == 0

    # 2. Boundary: two merged confirmed analyses -> rejecting one decrements hit_count & keeps active;
    #    repeat-rejecting is idempotent; rejecting the last confirmed revokes the case
    _seed_analysis(store, "ANA-MERGE-2", "ETCH-03/CH-B 第二次边缘环确认")
    r_m2 = client.post("/api/yms/analyses/ANA-MERGE-2/review", json={"decision": "confirmed"})
    assert r_m2.status_code == 200
    assert r_m2.json()["case_id"] == case_id
    assert r_m2.json()["merged"] is True
    assert store.list_verified_cases(status="active")[0]["hit_count"] == 2

    r_rej_m2 = client.post(
        "/api/yms/analyses/ANA-MERGE-2/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判"},
    )
    assert r_rej_m2.status_code == 200
    assert r_rej_m2.json()["revoked_case_ids"] == []
    active_after_one_rej = store.list_verified_cases(status="active")
    assert len(active_after_one_rej) == 1
    assert active_after_one_rej[0]["hit_count"] == 1
    assert active_after_one_rej[0]["analysis_id"] == "ANA-FLIP-1"

    # Repeat rejection of ANA-MERGE-2 must not revoke or double-decrement the remaining case
    r_rej_m2_again = client.post(
        "/api/yms/analyses/ANA-MERGE-2/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判"},
    )
    assert r_rej_m2_again.status_code == 200
    assert r_rej_m2_again.json()["revoked_case_ids"] == []
    assert store.list_verified_cases(status="active")[0]["hit_count"] == 1

    # Now reject the final backing analysis -> CASE-* is immediately revoked
    r_rej_last = client.post(
        "/api/yms/analyses/ANA-FLIP-1/review",
        json={"decision": "rejected", "rejection_reason": "归因机台错误"},
    )
    assert r_rej_last.status_code == 200
    assert r_rej_last.json()["revoked_case_ids"] == [case_id]
    assert store.get_verified_case_counts() == {"active_count": 0, "revoked_count": 1}

    # 3. Negative / Misoperation: fast_pass normal record cannot be confirmed or rejected (409 Conflict)
    store.save_analysis(
        analysis_id="ANA-FAST-01",
        wafer_id="LOT-202612-01-W02",
        lot_id="LOT-202612-01",
        vision_route="onnx_fast_pass",
        final_pattern="none",
        yield_pct=98.6,
        status="fast_pass",
        report={
            "defect_pattern": "none",
            "executive_summary": "[0-Token 快速放行] 正常晶圆",
            "root_cause_hypotheses": [],
        },
        trace=[],
        usage={},
    )
    with pytest.raises(ReviewStateError):
        store.submit_review("ANA-FAST-01", decision="confirmed")
    with pytest.raises(ValueError):
        store.submit_review("ANA-FAST-01", decision="rejected", rejection_reason="误操作")

    resp_fast_conf = client.post("/api/yms/analyses/ANA-FAST-01/review", json={"decision": "confirmed"})
    assert resp_fast_conf.status_code == 409
    assert "fast_pass" in resp_fast_conf.json()["detail"]

    resp_fast_rej = client.post(
        "/api/yms/analyses/ANA-FAST-01/review",
        json={"decision": "rejected", "rejection_reason": "误操作"},
    )
    assert resp_fast_rej.status_code == 409

    # Write -> Read-Back: fast_pass status and verified_cases counts remain intact
    fast_rec = client.get("/api/yms/analyses/ANA-FAST-01").json()
    assert fast_rec["status"] == "fast_pass"
    assert store.get_verified_case_counts() == {"active_count": 0, "revoked_count": 1}

    # 4. Frontend contract: YmsCaseKnowledgeView surfaces revoked_case_ids and hides review controls on fast_pass
    project_root = Path(__file__).resolve().parents[1]
    view_jsx = (project_root / "frontend" / "src" / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    assert "revoked_case_ids" in view_jsx
    assert 'a.status !== "fast_pass"' in view_jsx
