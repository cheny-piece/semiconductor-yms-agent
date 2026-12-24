from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.agent.knowledge import search_knowledge_and_cases, search_rejected_pitfalls
from app.agent.tools import YmsToolExecutor
from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import BASE_DIR, get_settings
from app.db.sqlite_store import YmsSqliteStore
import app.main as main_mod
from app.main import app
from scripts.replay_bad_cases import main as replay_cli_main

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _seed_rejected_analysis(
    sdb: YmsSqliteStore,
    *,
    analysis_id: str,
    wafer_id: str,
    lot_id: str,
    predicted_pattern: str,
    step_id: str,
    tool_id: str,
    chamber_id: str,
    reason: str,
    note: str = "",
) -> None:
    sdb.save_analysis(
        analysis_id=analysis_id,
        wafer_id=wafer_id,
        lot_id=lot_id,
        vision_route="onnx_only",
        final_pattern=predicted_pattern,
        yield_pct=81.2,
        status="pending_review",
        report={
            "defect_pattern": predicted_pattern,
            "is_composite": False,
            "severity": "high",
            "executive_summary": f"初判 {predicted_pattern} 由 {tool_id} {chamber_id} 导致",
            "root_cause_hypotheses": [
                {
                    "step_id": step_id,
                    "tool_id": tool_id,
                    "chamber_id": chamber_id,
                    "confidence": 0.85,
                    "rationale": "初判依据",
                    "evidence_ids": ["STAT-01"],
                }
            ],
            "cited_evidence_ids": ["ONNX-01", "STAT-01"],
            "eight_d_draft": {
                "d2_problem": "p",
                "d3_containment": ["c"],
                "d4_root_cause": "r",
                "d5_corrective_actions": ["a"],
                "d6_verification": ["v"],
            },
            "generation_mode": "deepseek_verified:deepseek-chat",
        },
        trace=[],
        usage={},
    )
    sdb.submit_review(
        analysis_id,
        decision="rejected",
        rejection_reason=reason,
        reviewer_note=note,
    )


def test_rejected_pitfalls_injected_without_evicting_kb_or_colliding(tmp_path) -> None:
    sdb = YmsSqliteStore(tmp_path / "pitfall_rag.db")
    _seed_rejected_analysis(
        sdb,
        analysis_id="YMS-REJ-001",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        predicted_pattern="Edge-Ring",
        step_id="CVD_OXIDE",
        tool_id="CVD-01",
        chamber_id="CH-A",
        reason="共性归因偏差",
        note="实际应优先排查 ETCH-03 CH-B Focus Ring 磨损",
    )
    _seed_rejected_analysis(
        sdb,
        analysis_id="YMS-REJ-002",
        wafer_id="LOT-202612-02-W01",
        lot_id="LOT-202612-02",
        predicted_pattern="Edge-Loc",
        step_id="LITHO_DUV",
        tool_id="SCAN-04",
        chamber_id="STAGE-1",
        reason="视觉误判",
    )
    # Pending analysis must NOT appear in pitfalls
    sdb.save_analysis(
        analysis_id="YMS-PEND-001",
        wafer_id="LOT-202612-01-W02",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=82.0,
        status="pending_review",
        report={"defect_pattern": "Edge-Ring", "executive_summary": "待复核记录"},
        trace=[],
        usage={},
    )

    # Happy path: positive KB-01 remains #1 while PITFALL-REJ-001 is appended and registered
    hits = search_knowledge_and_cases(
        query="Edge-Ring CVD-01 聚焦环",
        defect_type="Edge-Ring",
        sqlite_store=sdb,
        top_k=3,
    )
    assert hits[0]["evidence_id"] == "KB-01"
    pitfalls = [h for h in hits if h["source"] == "rejected_pitfall"]
    assert len(pitfalls) >= 1
    assert pitfalls[0]["evidence_id"] == "PITFALL-REJ-001"
    assert "共性归因偏差" in pitfalls[0]["title"]
    assert "ETCH-03 CH-B" in pitfalls[0]["mechanism"]
    assert all(p["analysis_id"] != "YMS-PEND-001" for p in pitfalls)

    # Boundary: include_pitfalls=False excludes rejected pitfalls
    no_pitfalls = search_knowledge_and_cases(
        query="Edge-Ring",
        defect_type="Edge-Ring",
        sqlite_store=sdb,
        top_k=3,
        include_pitfalls=False,
    )
    assert all(h["source"] != "rejected_pitfall" for h in no_pitfalls)

    # Boundary: Loc defect_type alone without Edge-Loc query must not match Edge-Loc pitfall via substring
    loc_only_pitfalls = search_rejected_pitfalls(
        query="",
        defect_type="Loc",
        sqlite_store=sdb,
        top_k=2,
    )
    assert all(p["defect_type"] != "Edge-Loc" for p in loc_only_pitfalls)

    # Tool integration: YmsToolExecutor registers PITFALL-* into valid_evidence_ids
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    executor = YmsToolExecutor(ddb, sdb, "LOT-202612-01-W01", [0.1] * 28)
    tool_res = executor.execute("search_yms_knowledge", {"query": "Edge-Ring CVD-01", "defect_type": "Edge-Ring"})
    assert tool_res["ok"] is True
    assert "PITFALL-REJ-001" in executor.valid_evidence_ids


def test_bad_cases_replay_api_write_readback_and_boundary_cases(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "replay_api.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(get_settings(), sqlite_path=db_path)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)

    client = TestClient(app)

    # 1. Boundary: empty bad-case queue returns clean zeroed summary
    empty_resp = client.get("/api/yms/analyses/bad-cases/replay")
    assert empty_resp.status_code == 200
    empty_body = empty_resp.json()
    assert empty_body["total_bad_cases"] == 0
    assert empty_body["items"] == []
    assert empty_body["onnx_truth_match_rate"] is None

    # Negative: invalid limit bounds rejected with 422
    assert client.get("/api/yms/analyses/bad-cases/replay?limit=0").status_code == 422
    assert client.get("/api/yms/analyses/bad-cases/replay?limit=101").status_code == 422

    # 2. Write -> Read-Back: save an erroneous prediction + custom missing-wafer prediction, reject via HTTP API
    sdb.save_analysis(
        analysis_id="YMS-BAD-LIVE-1",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Scratch",  # wrong pattern vs DuckDB true_pattern Edge-Ring
        yield_pct=79.8,
        status="pending_review",
        report={
            "defect_pattern": "Scratch",
            "severity": "high",
            "executive_summary": "误判为 Scratch",
            "root_cause_hypotheses": [
                {"step_id": "CMP_POLISH", "tool_id": "CMP-01", "chamber_id": "PLATEN-2", "confidence": 0.8}
            ],
            "cited_evidence_ids": ["ONNX-01"],
        },
        trace=[],
        usage={},
    )
    sdb.save_analysis(
        analysis_id="YMS-BAD-CUSTOM-1",
        wafer_id="CUSTOM-UPLOAD-999",
        lot_id="CUSTOM_UPLOAD",
        vision_route="onnx_only",
        final_pattern="Center",
        yield_pct=88.0,
        status="pending_review",
        report={"defect_pattern": "Center", "executive_summary": "自定义上传样本"},
        trace=[],
        usage={},
    )
    # Also insert a corrupt report_json rejected row directly to verify resilience
    with sdb._connect() as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                analysis_id, wafer_id, lot_id, vision_route, final_pattern,
                yield_pct, status, rejection_reason, reviewer_note, report_json,
                trace_json, usage_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'rejected', '数据异常', '', '{not-json', '[]', '{}', '2026-12-24T00:00:00+00:00', '2026-12-24T00:00:00+00:00')
            """,
            ("YMS-BAD-CORRUPT", "UNKNOWN-WAFER", "CUSTOM_UPLOAD", "onnx_only", "Donut", 85.0),
        )

    rej1 = client.post(
        "/api/yms/analyses/YMS-BAD-LIVE-1/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判", "reviewer_note": "实为 Edge-Ring"},
    )
    assert rej1.status_code == 200
    rej2 = client.post(
        "/api/yms/analyses/YMS-BAD-CUSTOM-1/review",
        json={"decision": "rejected", "rejection_reason": "工艺建议不准确"},
    )
    assert rej2.status_code == 200

    # Read-back 1: JSONL export
    jsonl_resp = client.get("/api/yms/analyses/bad-cases.jsonl")
    assert jsonl_resp.status_code == 200
    exported_rows = [json.loads(line) for line in jsonl_resp.text.splitlines() if line.strip()]
    assert len(exported_rows) == 3
    live_row = next(r for r in exported_rows if r["analysis_id"] == "YMS-BAD-LIVE-1")
    assert live_row["root_tool"] == "CMP-01"

    # Read-back 2: Replay preview endpoint (not shadowed by /api/yms/analyses/{analysis_id})
    replay_resp = client.get("/api/yms/analyses/bad-cases/replay?limit=20")
    assert replay_resp.status_code == 200
    rep = replay_resp.json()
    assert rep["total_bad_cases"] == 3
    assert rep["replayed_with_duckdb"] == 1
    assert rep["skipped_missing_wafer"] == 2
    assert rep["onnx_truth_match_count"] == 1
    assert rep["onnx_truth_match_rate"] == 1.0
    assert rep["pattern_changed_count"] == 1
    assert rep["pitfall_injected_count"] >= 2

    live_item = next(it for it in rep["items"] if it["analysis_id"] == "YMS-BAD-LIVE-1")
    assert live_item["true_pattern"] == "Edge-Ring"
    assert live_item["replay_pattern"] == "Edge-Ring"
    assert live_item["onnx_matches_truth"] is True
    assert live_item["replay_top_suspect"]["tool_id"] == "ETCH-03"
    assert live_item["replay_top_suspect"]["chamber_id"] == "CH-B"
    assert live_item["replay_top_suspect"]["p_value_fdr"] is not None
    assert live_item["pitfall_injected"] is True

    # Read-back 3: Knowledge search API surfaces rejected pitfall + UI replay preview contract check
    kb_resp = client.get("/api/yms/knowledge/search?q=Scratch%20CMP-01&defect_type=Scratch")
    assert kb_resp.status_code == 200
    kb_results = kb_resp.json()["results"]
    pitfall_hit = next(h for h in kb_results if h["source"] == "rejected_pitfall")
    assert pitfall_hit["title"] and pitfall_hit["mechanism"] and pitfall_hit["wat_signature"]

    kb_jsx = (PROJECT_ROOT / "frontend" / "src" / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    for token in (
        "rejected_pitfall",
        "/api/yms/analyses/bad-cases/replay",
        "onnx_truth_match_rate",
        "pitfall_injection_rate",
        "rejection_breakdown",
        "replay_top_suspect",
        "pitfall_evidence_ids",
        "replayError",
        "replayData.total_bad_cases === 0",
    ):
        assert token in kb_jsx

    # Read-back 4: Export 8D markdown report & single analysis via async routes
    detail_resp = client.get("/api/yms/analyses/YMS-BAD-LIVE-1")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["status"] == "rejected"
    md_resp = client.get("/api/yms/analyses/YMS-BAD-LIVE-1/report.md")
    assert md_resp.status_code == 200
    assert "YMS-BAD-LIVE-1" in md_resp.text


def test_replay_bad_cases_cli_export_and_offline_eval(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "cli_replay.db"
    sdb = YmsSqliteStore(db_path)
    _seed_rejected_analysis(
        sdb,
        analysis_id="YMS-CLI-REJ-1",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        predicted_pattern="Random",
        step_id="CVD_OXIDE",
        tool_id="CVD-02",
        chamber_id="CH-A",
        reason="视觉误判",
        note="应由 ONNX 纠正为 Edge-Ring",
    )

    cfg = replace(get_settings(), sqlite_path=db_path)
    monkeypatch.setattr("scripts.replay_bad_cases.get_settings", lambda: cfg)

    jsonl_out = tmp_path / "exported_bad_cases.jsonl"
    report_out = tmp_path / "replay_report.json"

    report = replay_cli_main(
        [
            "--export-jsonl",
            str(jsonl_out),
            "--jsonl",
            str(jsonl_out),
            "--limit",
            "10",
            "--out",
            str(report_out),
        ]
    )
    assert jsonl_out.exists()
    assert report_out.exists()
    assert report["exported_count"] == 1
    assert report["total_bad_cases"] == 1
    assert report["onnx_truth_match_rate"] == 1.0
    assert report["pitfall_injected_count"] == 1
    saved = json.loads(report_out.read_text(encoding="utf-8"))
    assert saved["items"][0]["analysis_id"] == "YMS-CLI-REJ-1"

    # Negative: missing --jsonl file raises FileNotFoundError
    try:
        replay_cli_main(["--jsonl", str(tmp_path / "missing.jsonl")])
        assert False, "Expected FileNotFoundError for missing JSONL"
    except FileNotFoundError:
        pass
