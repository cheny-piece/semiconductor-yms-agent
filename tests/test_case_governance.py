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


def test_round67_p1_23_merged_case_idempotent_hits_linked_case_id_and_legacy_backfill(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import json
    import sqlite3

    db_path = tmp_path / "round67_merged_cases.db"
    store = YmsSqliteStore(db_path)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)
    client = TestClient(app)

    # 1. Happy path + Write -> Read-Back: merge 3 distinct analyses into one CASE-* and verify all 3 keep linked_case_id
    for aid, summary in (
        ("ANA-M-01", "ETCH-03/CH-B 聚焦环磨损 #1"),
        ("ANA-M-02", "ETCH-03/CH-B 聚焦环磨损 #2"),
        ("ANA-M-03", "ETCH-03/CH-B 聚焦环磨损 #3"),
    ):
        _seed_analysis(store, aid, summary)

    r1 = client.post("/api/yms/analyses/ANA-M-01/review", json={"decision": "confirmed"})
    r2 = client.post("/api/yms/analyses/ANA-M-02/review", json={"decision": "confirmed"})
    r3 = client.post("/api/yms/analyses/ANA-M-03/review", json={"decision": "confirmed"})
    assert r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200
    case_id = r1.json()["case_id"]
    assert case_id is not None
    assert r2.json()["case_id"] == case_id and r2.json()["merged"] is True
    assert r3.json()["case_id"] == case_id and r3.json()["merged"] is True

    active_cases = client.get("/api/yms/cases?status=active").json()["cases"]
    assert len(active_cases) == 1
    assert active_cases[0]["hit_count"] == 3

    # Every merged analysis (including older ANA-M-01 & ANA-M-02, not just latest ANA-M-03) preserves linked_case_id
    confirmed_list = client.get("/api/yms/analyses?status=confirmed&limit=20").json()["analyses"]
    by_aid = {row["analysis_id"]: row for row in confirmed_list}
    for aid in ("ANA-M-01", "ANA-M-02", "ANA-M-03"):
        assert by_aid[aid]["linked_case_id"] == case_id
        detail = client.get(f"/api/yms/analyses/{aid}").json()
        assert detail["linked_case_id"] == case_id

    # 2. Boundary / Anti-inflation: alternating sequential & concurrent re-confirmations must NEVER inflate hit_count
    for repeat_aid in ("ANA-M-01", "ANA-M-02", "ANA-M-01", "ANA-M-03", "ANA-M-02"):
        rep_resp = client.post(f"/api/yms/analyses/{repeat_aid}/review", json={"decision": "confirmed"})
        assert rep_resp.status_code == 200
        assert rep_resp.json()["case_id"] == case_id
    assert store.list_verified_cases(status="active")[0]["hit_count"] == 3

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [
            pool.submit(store.submit_review, aid, "confirmed")
            for aid in ("ANA-M-01", "ANA-M-02", "ANA-M-03", "ANA-M-01", "ANA-M-02", "ANA-M-03")
        ]
        for f in futs:
            res = f.result()
            assert res["case_id"] == case_id
    assert store.list_verified_cases(status="active")[0]["hit_count"] == 3

    # 3. Partial rejection, re-confirmation, and manual revoke/restore consistency
    rej1 = client.post(
        "/api/yms/analyses/ANA-M-01/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判"},
    )
    assert rej1.status_code == 200 and rej1.json()["revoked_case_ids"] == []
    assert store.list_verified_cases(status="active")[0]["hit_count"] == 2
    assert client.get("/api/yms/analyses/ANA-M-01").json()["linked_case_id"] is None
    assert client.get("/api/yms/analyses/ANA-M-02").json()["linked_case_id"] == case_id
    assert client.get("/api/yms/analyses/ANA-M-03").json()["linked_case_id"] == case_id

    # Re-confirming ANA-M-01 brings hit_count back to 3 cleanly
    reconf1 = client.post("/api/yms/analyses/ANA-M-01/review", json={"decision": "confirmed"})
    assert reconf1.status_code == 200 and reconf1.json()["case_id"] == case_id
    assert store.list_verified_cases(status="active")[0]["hit_count"] == 3
    assert client.get("/api/yms/analyses/ANA-M-01").json()["linked_case_id"] == case_id

    # Manual revoke + re-confirming older ANA-M-01 restores the SAME case (no duplicate CASE-*) with hit_count == 3
    assert client.post(f"/api/yms/cases/{case_id}/revoke", json={"reason": "暂停排查"}).status_code == 200
    reconf_after_rev = client.post("/api/yms/analyses/ANA-M-01/review", json={"decision": "confirmed"})
    assert reconf_after_rev.status_code == 200
    assert reconf_after_rev.json()["case_id"] == case_id
    assert store.get_verified_case_counts() == {"active_count": 1, "revoked_count": 0}
    assert store.list_verified_cases(status="active")[0]["hit_count"] == 3

    # Manual revoke -> reject ANA-M-03 while ANA-M-01 & ANA-M-02 remain confirmed -> restore succeeds with hit_count == 2
    assert client.post(f"/api/yms/cases/{case_id}/revoke", json={"reason": "复查中"}).status_code == 200
    assert client.post(
        "/api/yms/analyses/ANA-M-03/review",
        json={"decision": "rejected", "rejection_reason": "共性归因偏差"},
    ).status_code == 200
    restore_ok = client.post(f"/api/yms/cases/{case_id}/restore")
    assert restore_ok.status_code == 200
    restored_case = restore_ok.json()["case"]
    assert restored_case["status"] == "active"
    assert restored_case["hit_count"] == 2
    assert restored_case["analysis_id"] in {"ANA-M-01", "ANA-M-02"}

    # Negative: rejecting all remaining confirmed analyses auto-revokes case and blocks direct restore (409)
    assert client.post("/api/yms/analyses/ANA-M-01/review", json={"decision": "rejected", "rejection_reason": "误判"}).status_code == 200
    rej_final = client.post("/api/yms/analyses/ANA-M-02/review", json={"decision": "rejected", "rejection_reason": "误判"})
    assert rej_final.status_code == 200
    assert rej_final.json()["revoked_case_ids"] == [case_id]
    assert client.post(f"/api/yms/cases/{case_id}/restore").status_code == 409

    # 4. Legacy DB migration backfill: pre-Round-67 DB without verified_case_analyses recovers old linked_case_id & idempotency
    legacy_db = tmp_path / "legacy_pre_r67.db"
    rep_json = json.dumps(
        {
            "defect_pattern": "Edge-Ring",
            "executive_summary": "legacy merged summary",
            "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}],
            "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
        },
        ensure_ascii=False,
    )
    with sqlite3.connect(str(legacy_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE analyses (
                analysis_id TEXT PRIMARY KEY, wafer_id TEXT, lot_id TEXT, vision_route TEXT,
                final_pattern TEXT, yield_pct REAL, status TEXT NOT NULL, rejection_reason TEXT,
                reviewer_note TEXT, report_json TEXT NOT NULL, trace_json TEXT NOT NULL,
                usage_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE verified_cases (
                case_id TEXT PRIMARY KEY, analysis_id TEXT NOT NULL, defect_pattern TEXT NOT NULL,
                root_step TEXT, root_tool TEXT, root_chamber TEXT, summary TEXT NOT NULL,
                corrective_action TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active',
                revoked_reason TEXT, revoked_at TEXT, hit_count INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );
            """
        )
        for aid, ts in (("LEG-01", "2026-12-20T01:00:00+00:00"), ("LEG-02", "2026-12-20T02:00:00+00:00")):
            conn.execute(
                "INSERT INTO analyses VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (aid, "W-LEG", "LOT-LEG", "onnx_only", "Edge-Ring", 80.0, "confirmed", None, None, rep_json, "[]", "{}", ts, ts),
            )
        # Legacy DB only stored latest analysis_id='LEG-02' with hit_count=2
        conn.execute(
            "INSERT INTO verified_cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("CASE-LEG01", "LEG-02", "Edge-Ring", "ETCH_MAIN", "ETCH-03", "CH-B", "legacy", "fix", "active", None, None, 2, "2026-12-20T01:00:00+00:00"),
        )
        conn.commit()

    legacy_store = YmsSqliteStore(legacy_db)
    leg_list = {r["analysis_id"]: r for r in legacy_store.list_recent_analyses(limit=10)}
    assert leg_list["LEG-01"]["linked_case_id"] == "CASE-LEG01"
    assert leg_list["LEG-02"]["linked_case_id"] == "CASE-LEG01"
    assert legacy_store.get_analysis("LEG-01")["linked_case_id"] == "CASE-LEG01"

    # Re-confirming LEG-01 on migrated DB must be idempotent (hit_count stays 2, not 3)
    leg_reconf = legacy_store.submit_review("LEG-01", decision="confirmed")
    assert leg_reconf["case_id"] == "CASE-LEG01"
    assert legacy_store.list_verified_cases(status="active")[0]["hit_count"] == 2


def test_round74_p1_27_reject_does_not_resurrect_revoked_case_analysis_or_pollute_rag(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import json
    import sqlite3

    db_path = tmp_path / "round74_p1_27.db"
    store = YmsSqliteStore(db_path)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)
    client = TestClient(app)

    # 1. Core Happy Path + Write -> Read-Back + RAG Contract:
    #    Confirm A1 -> CASE-1 -> manually revoke CASE-1 -> confirm A2 (same signature) -> CASE-2
    #    -> reject A2 MUST auto-revoke CASE-2, NEVER steal/resurrect A1 from revoked CASE-1,
    #    and RAG MUST return PITFALL-A2 with ZERO active CASE-* (no CASE-*/PITFALL-* double-active pollution).
    _seed_analysis(store, "ANA-R74-A1", "ETCH-03/CH-B 旧版聚焦环磨损结论")
    _seed_analysis(store, "ANA-R74-A2", "ETCH-03/CH-B 新版聚焦环磨损结论")

    r_a1 = client.post("/api/yms/analyses/ANA-R74-A1/review", json={"decision": "confirmed"})
    assert r_a1.status_code == 200
    case1_id = r_a1.json()["case_id"]
    assert case1_id

    rev_c1 = client.post(f"/api/yms/cases/{case1_id}/revoke", json={"reason": "旧工艺结论已废弃"})
    assert rev_c1.status_code == 200

    r_a2 = client.post("/api/yms/analyses/ANA-R74-A2/review", json={"decision": "confirmed"})
    assert r_a2.status_code == 200
    case2_id = r_a2.json()["case_id"]
    assert case2_id and case2_id != case1_id and r_a2.json()["merged"] is False

    # Simulate service restart (_init_schema / _backfill_verified_case_links):
    # must NOT cross-link A1 (revoked CASE-1) onto active CASE-2.
    YmsSqliteStore._INITIALIZED_PATHS.discard(db_path.resolve())
    store = YmsSqliteStore(db_path)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)
    with sqlite3.connect(str(db_path)) as conn:
        c2_links = {
            r[0]
            for r in conn.execute(
                "SELECT analysis_id FROM verified_case_analyses WHERE case_id = ?",
                (case2_id,),
            ).fetchall()
        }
        c1_links = {
            r[0]
            for r in conn.execute(
                "SELECT analysis_id FROM verified_case_analyses WHERE case_id = ?",
                (case1_id,),
            ).fetchall()
        }
    assert c2_links == {"ANA-R74-A2"}
    assert c1_links == {"ANA-R74-A1"}

    # Reject A2: CASE-2 MUST be revoked cleanly; A1 MUST stay solely on revoked CASE-1.
    rej_a2 = client.post(
        "/api/yms/analyses/ANA-R74-A2/review",
        json={"decision": "rejected", "rejection_reason": "归因机台错误", "reviewer_note": "实为外围传输划伤"},
    )
    assert rej_a2.status_code == 200
    rej_body = rej_a2.json()
    assert rej_body["status"] == "rejected"
    assert rej_body["case_id"] is None
    assert rej_body["revoked_case_ids"] == [case2_id]

    cases_after = client.get("/api/yms/cases?status=all").json()
    assert cases_after["active_count"] == 0
    assert cases_after["revoked_count"] == 2
    by_cid = {c["case_id"]: c for c in cases_after["cases"]}
    assert by_cid[case1_id]["status"] == "revoked"
    assert by_cid[case1_id]["analysis_id"] == "ANA-R74-A1"
    assert by_cid[case2_id]["status"] == "revoked"
    assert by_cid[case2_id]["analysis_id"] == "ANA-R74-A2"

    # A2 has linked_case_id=None, and direct restore of auto-revoked CASE-2 is blocked (409)
    assert client.get("/api/yms/analyses/ANA-R74-A2").json()["linked_case_id"] is None
    assert client.post(f"/api/yms/cases/{case2_id}/restore").status_code == 409

    # RAG retrieval returns PITFALL-ANA-R74-A2 and ZERO active CASE-* (zero double-active pollution)
    rag_hits = search_knowledge_and_cases(
        "Edge-Ring ETCH-03 聚焦环",
        defect_type="Edge-Ring",
        sqlite_store=store,
        top_k=10,
        include_pitfalls=True,
    )
    assert any(h["evidence_id"] == "PITFALL-ANA-R74-A2" for h in rag_hits)
    assert all(not str(h["evidence_id"]).startswith("CASE-") for h in rag_hits)

    # 2. Boundary: merged active CASE-3 (A3 + A4) coexisting with manually revoked CASE-1 (A1):
    #    - Rejecting A3 decrements CASE-3 hit_count 2 -> 1 (does NOT pull A1 to inflate back to 2)
    #    - Rejecting A1 (owned by revoked CASE-1) does NOT disturb active CASE-3 (backed by A4)
    #    - Rejecting A4 then revokes CASE-3 cleanly
    _seed_analysis(store, "ANA-R74-A3", "ETCH-03/CH-B 第三次边缘环")
    _seed_analysis(store, "ANA-R74-A4", "ETCH-03/CH-B 第四次边缘环")
    r_a3 = client.post("/api/yms/analyses/ANA-R74-A3/review", json={"decision": "confirmed"})
    r_a4 = client.post("/api/yms/analyses/ANA-R74-A4/review", json={"decision": "confirmed"})
    assert r_a3.status_code == 200 and r_a4.status_code == 200
    case3_id = r_a3.json()["case_id"]
    assert r_a4.json()["case_id"] == case3_id and r_a4.json()["merged"] is True
    assert store.list_verified_cases(status="active")[0]["hit_count"] == 2

    rej_a3 = client.post(
        "/api/yms/analyses/ANA-R74-A3/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判"},
    )
    assert rej_a3.status_code == 200
    assert rej_a3.json()["revoked_case_ids"] == []
    active_after_a3 = store.list_verified_cases(status="active")
    assert len(active_after_a3) == 1
    assert active_after_a3[0]["case_id"] == case3_id
    assert active_after_a3[0]["hit_count"] == 1
    assert active_after_a3[0]["analysis_id"] == "ANA-R74-A4"

    # Negative / cross-case isolation: rejecting A1 (from revoked CASE-1) leaves active CASE-3 intact
    rej_a1 = client.post(
        "/api/yms/analyses/ANA-R74-A1/review",
        json={"decision": "rejected", "rejection_reason": "确认废弃"},
    )
    assert rej_a1.status_code == 200
    assert rej_a1.json()["revoked_case_ids"] == []
    active_after_a1 = store.list_verified_cases(status="active")
    assert len(active_after_a1) == 1
    assert active_after_a1[0]["case_id"] == case3_id
    assert active_after_a1[0]["hit_count"] == 1
    assert active_after_a1[0]["analysis_id"] == "ANA-R74-A4"
    # And now revoked CASE-1 can no longer be restored because A1 is rejected (409)
    assert client.post(f"/api/yms/cases/{case1_id}/restore").status_code == 409

    # Rejecting final backing A4 revokes CASE-3
    rej_a4 = client.post(
        "/api/yms/analyses/ANA-R74-A4/review",
        json={"decision": "rejected", "rejection_reason": "归因偏差"},
    )
    assert rej_a4.status_code == 200
    assert rej_a4.json()["revoked_case_ids"] == [case3_id]
    assert store.get_verified_case_counts() == {"active_count": 0, "revoked_count": 3}

    # 3. Legacy fallback boundary (unlinked DB rows without verified_case_analyses):
    #    - CASE-LEG-REV (revoked, analysis_id='LEG-REV-1') and CASE-LEG-ACT (active, analysis_id='LEG-ACT-2',
    #      plus unlinked merged 'LEG-ACT-1') exist without vca rows.
    #    - Rejecting LEG-ACT-2 keeps LEG-ACT-1 (hit_count=1) and EXCLUDES LEG-REV-1;
    #    - Rejecting LEG-ACT-1 then revokes CASE-LEG-ACT cleanly and NEVER resurrects LEG-REV-1.
    legacy_db = tmp_path / "round74_legacy_no_vca.db"
    legacy_store = YmsSqliteStore(legacy_db)
    rep_json = json.dumps(
        {
            "defect_pattern": "Edge-Ring",
            "executive_summary": "legacy summary",
            "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}],
            "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
        },
        ensure_ascii=False,
    )
    with sqlite3.connect(str(legacy_db)) as conn:
        for aid, ts in (
            ("LEG-REV-1", "2026-12-20T01:00:00+00:00"),
            ("LEG-ACT-1", "2026-12-20T02:00:00+00:00"),
            ("LEG-ACT-2", "2026-12-20T03:00:00+00:00"),
        ):
            conn.execute(
                "INSERT INTO analyses VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (aid, "W-LEG", "LOT-LEG", "onnx_only", "Edge-Ring", 80.0, "confirmed", None, None, rep_json, "[]", "{}", ts, ts),
            )
        # Insert revoked and active cases directly with NO verified_case_analyses rows
        conn.execute(
            "INSERT INTO verified_cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("CASE-LEG-REV", "LEG-REV-1", "Edge-Ring", "ETCH_MAIN", "ETCH-03", "CH-B", "old", "fix", "revoked", "手动废弃", "2026-12-20T01:30:00+00:00", 1, "2026-12-20T01:00:00+00:00"),
        )
        conn.execute(
            "INSERT INTO verified_cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("CASE-LEG-ACT", "LEG-ACT-2", "Edge-Ring", "ETCH_MAIN", "ETCH-03", "CH-B", "new", "fix", "active", None, None, 2, "2026-12-20T02:00:00+00:00"),
        )
        conn.commit()

    # Reject LEG-ACT-2: legacy fallback recovers ONLY unlinked LEG-ACT-1, excluding revoked LEG-REV-1
    leg_rej1 = legacy_store.submit_review("LEG-ACT-2", decision="rejected", rejection_reason="样本误判")
    assert leg_rej1["revoked_case_ids"] == []
    leg_active = legacy_store.list_verified_cases(status="active")
    assert len(leg_active) == 1
    assert leg_active[0]["case_id"] == "CASE-LEG-ACT"
    assert leg_active[0]["hit_count"] == 1
    assert leg_active[0]["analysis_id"] == "LEG-ACT-1"

    # Reject LEG-ACT-1: CASE-LEG-ACT must now be revoked; LEG-REV-1 must NEVER resurrect
    leg_rej2 = legacy_store.submit_review("LEG-ACT-1", decision="rejected", rejection_reason="归因错误")
    assert leg_rej2["revoked_case_ids"] == ["CASE-LEG-ACT"]
    assert legacy_store.get_verified_case_counts() == {"active_count": 0, "revoked_count": 2}

    # Confirming a new LEG-NEW-1 into a legacy unlinked active case via _seed_missing_case_links_conn
    # also excludes LEG-REV-1 from revoked CASE-LEG-REV
    with sqlite3.connect(str(legacy_db)) as conn:
        conn.execute(
            "INSERT INTO analyses VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("LEG-SOLO-1", "W-LEG", "LOT-LEG", "onnx_only", "Edge-Ring", 80.0, "confirmed", None, None, rep_json, "[]", "{}", "2026-12-21T01:00:00+00:00", "2026-12-21T01:00:00+00:00"),
        )
        conn.execute(
            "INSERT INTO verified_cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("CASE-LEG-SOLO", "LEG-SOLO-1", "Edge-Ring", "ETCH_MAIN", "ETCH-03", "CH-B", "solo", "fix", "active", None, None, 1, "2026-12-21T01:00:00+00:00"),
        )
        conn.commit()
    _seed_analysis(legacy_store, "LEG-SOLO-2", "ETCH-03/CH-B 合并到无关联表旧案例")
    leg_merge = legacy_store.submit_review("LEG-SOLO-2", decision="confirmed")
    assert leg_merge["case_id"] == "CASE-LEG-SOLO" and leg_merge["merged"] is True
    # Must be 2 (LEG-SOLO-1 + LEG-SOLO-2), NOT 3 (LEG-REV-1 must stay excluded!)
    assert legacy_store.list_verified_cases(status="active")[0]["hit_count"] == 2


