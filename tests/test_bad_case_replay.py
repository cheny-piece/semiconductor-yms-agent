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


def test_bad_case_replay_boundary_resilience_and_composite_dual_chamber(tmp_path, monkeypatch) -> None:
    import duckdb
    from app.agent.bad_case_replay import load_bad_cases_jsonl, run_bad_case_replay
    from app.analytics.commonality import run_lot_commonality_analysis

    sdb = YmsSqliteStore(tmp_path / "boundary_replay.db")
    _seed_rejected_analysis(
        sdb,
        analysis_id="YMS-COMP-REJ-1",
        wafer_id="COMP-LOT-W01",
        lot_id="COMP-LOT",
        predicted_pattern="Random",
        step_id="LITHO_DUV",
        tool_id="SCAN-03",
        chamber_id="STAGE-1",
        reason="共性归因偏差",
        note="复合双腔室应同时检出 ETCH-03 CH-B 与 CMP-01 PLATEN-2",
    )

    # 1. Missing DuckDB file degrades gracefully (no FileNotFoundError) in both API helper & CLI
    missing_ddb = YmsDuckDBStore(tmp_path / "missing_yms.duckdb")
    missing_cfg = replace(get_settings(), sqlite_path=tmp_path / "boundary_replay.db", duckdb_path=tmp_path / "missing_yms.duckdb")
    missing_res = run_bad_case_replay(sdb, missing_ddb, missing_cfg, limit=10)
    assert missing_res["total_bad_cases"] == 1
    assert missing_res["duckdb_available"] is False
    assert missing_res["replayed_with_duckdb"] == 0
    assert missing_res["skipped_missing_wafer"] == 1
    assert missing_res["pitfall_injected_count"] == 1
    json.dumps(missing_res, allow_nan=False)

    monkeypatch.setattr("scripts.replay_bad_cases.get_settings", lambda: missing_cfg)
    cli_out = tmp_path / "missing_ddb_report.json"
    cli_missing_res = replay_cli_main(["--limit", "0", "--out", str(cli_out)])
    assert cli_missing_res["duckdb_available"] is False
    assert cli_out.exists()

    # 2. Corrupt JSONL lines, non-numeric/NaN/Inf/percent yield_pct, and non-dict rows are sanitized
    dirty_jsonl = tmp_path / "dirty_bad_cases.jsonl"
    dirty_jsonl.write_text(
        "\n".join(
            [
                "{not-valid-json",
                "12345",
                json.dumps({"analysis_id": "A-STR-YLD", "wafer_id": "W-NONE", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Center", "yield_pct": "81.5%", "rejection_reason": "视觉误判"}),
                json.dumps({"analysis_id": "A-BAD-YLD", "wafer_id": "W-BAD", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Donut", "yield_pct": "N/A", "rejection_reason": "工艺建议不准确"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_bad_cases_jsonl(dirty_jsonl, limit=20)
    assert len(loaded) == 2
    assert loaded[0]["yield_pct"] == 81.5
    assert loaded[1]["yield_pct"] is None

    nan_cases = loaded + [
        {"analysis_id": "A-NAN", "wafer_id": "W-NAN", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Scratch", "yield_pct": float("nan")},
        {"analysis_id": "A-INF", "wafer_id": "W-INF", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Loc", "yield_pct": float("inf")},
        "not-a-dict",  # type: ignore[list-item]
    ]
    sanitized_res = run_bad_case_replay(sdb, missing_ddb, missing_cfg, bad_cases=nan_cases, limit=20)
    assert sanitized_res["total_bad_cases"] == 4
    assert [it["original_yield_pct"] for it in sanitized_res["items"]] == [81.5, None, None, None]
    json.dumps(sanitized_res, allow_nan=False)

    # 3. Synthetic DuckDB with composite dual-chamber lot + NULL/NaN yield_pct + corrupt empty wafer_map
    comp_db = tmp_path / "comp_boundary.duckdb"
    conn = duckdb.connect(str(comp_db))
    conn.execute(
        """
        CREATE TABLE wafers (
            wafer_id VARCHAR PRIMARY KEY, lot_id VARCHAR, slot_no INTEGER,
            product_code VARCHAR, yield_pct DOUBLE, total_dies INTEGER,
            fail_dies INTEGER, is_abnormal BOOLEAN, true_pattern VARCHAR,
            is_composite BOOLEAN, created_date VARCHAR,
            wafer_map_json VARCHAR, feature_vec_json VARCHAR
        );
        CREATE TABLE lot_routing (
            lot_id VARCHAR, wafer_id VARCHAR, step_seq INTEGER,
            step_id VARCHAR, tool_id VARCHAR, chamber_id VARCHAR,
            recipe_id VARCHAR, process_time VARCHAR
        );
        CREATE VIEW v_wafer_summary AS
        SELECT wafer_id, lot_id, slot_no, product_code, yield_pct, total_dies, fail_dies,
               is_abnormal, true_pattern, is_composite, created_date FROM wafers;
        CREATE VIEW v_lot_routing AS SELECT * FROM lot_routing;
        """
    )
    wafer_rows = []
    routing_rows = []
    valid_map = json.dumps([[0, 1, 1, 0], [1, 2, 2, 1], [1, 2, 2, 1], [0, 1, 1, 0]])
    for slot in range(1, 25):
        wid = f"COMP-LOT-W{slot:02d}"
        is_a = slot <= 8
        is_b = 9 <= slot <= 16
        is_abn = is_a or is_b
        # Intentionally inject NULL yield_pct on slot 1 and empty corrupt map on slot 1 to verify resilience
        yld = None if slot == 1 else (72.0 if is_a else (84.0 if is_b else 98.2))
        wmap = "[]" if slot == 1 else valid_map
        wafer_rows.append(
            (wid, "COMP-LOT", slot, "N7_TEST", yld, 12, 4 if is_abn else 0, is_abn, "Edge-Ring" if is_abn else "none", is_abn, "2026-12-24", wmap, "[]")
        )
        routing_rows.append(("COMP-LOT", wid, 20, "ETCH_MAIN", "ETCH-03" if is_a else "ETCH-02", "CH-B" if is_a else "CH-A", "RCP_E", "2026-12-24"))
        routing_rows.append(("COMP-LOT", wid, 40, "CMP_POLISH", "CMP-01" if is_b else "CMP-02", "PLATEN-2" if is_b else "PLATEN-1", "RCP_C", "2026-12-24"))
    conn.executemany("INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", wafer_rows)
    conn.executemany("INSERT INTO lot_routing VALUES (?,?,?,?,?,?,?,?)", routing_rows)
    conn.close()

    comp_ddb = YmsDuckDBStore(comp_db)
    commonality_res = run_lot_commonality_analysis(comp_ddb, lot_id="COMP-LOT", top_k=6)
    assert commonality_res["composite_unmasked"] is True
    sig_pairs = {(s["tool_id"], s["chamber_id"]) for s in commonality_res["suspects"] if s["is_significant"]}
    assert ("ETCH-03", "CH-B") in sig_pairs
    assert ("CMP-01", "PLATEN-2") in sig_pairs
    json.dumps(commonality_res, allow_nan=False)

    # Empty wafer_map on COMP-LOT-W01 is safely skipped while composite dual-chamber suspects are preserved
    comp_cfg = replace(get_settings(), sqlite_path=tmp_path / "boundary_replay.db", duckdb_path=comp_db)
    comp_replay = run_bad_case_replay(sdb, comp_ddb, comp_cfg, limit=10)
    assert comp_replay["duckdb_available"] is True
    assert comp_replay["replayed_with_duckdb"] == 0
    assert comp_replay["skipped_missing_wafer"] == 1
    assert comp_replay["composite_lot_cases"] == 1
    item0 = comp_replay["items"][0]
    assert item0["composite_unmasked"] is True
    replay_pairs = {(s["tool_id"], s["chamber_id"]) for s in item0["replay_significant_suspects"]}
    assert ("ETCH-03", "CH-B") in replay_pairs
    assert ("CMP-01", "PLATEN-2") in replay_pairs
    json.dumps(comp_replay, allow_nan=False)

    # Write -> Read-Back via API endpoint with composite lot
    monkeypatch.setattr(main_mod, "get_settings", lambda: comp_cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(main_mod.YmsDuckDBStore, "from_settings", lambda _cfg=None: comp_ddb)
    api_resp = TestClient(app).get("/api/yms/analyses/bad-cases/replay?limit=10")
    assert api_resp.status_code == 200
    api_data = api_resp.json()
    assert api_data["composite_lot_cases"] == 1
    assert api_data["items"][0]["composite_unmasked"] is True


def test_bad_case_replay_missing_onnx_exceptions_and_helper_branches(tmp_path, monkeypatch) -> None:
    from app.agent import bad_case_replay as replay_mod
    from app.vision.onnx_infer import VisionPrediction, WaferOnnxClassifier

    # 1. _safe_yield_pct & _format_suspect_entry branches
    assert replay_mod._safe_yield_pct(True) is None
    assert replay_mod._safe_yield_pct(False) is None
    assert replay_mod._safe_yield_pct("   ") is None
    assert replay_mod._safe_yield_pct("1e500") is None
    assert replay_mod._safe_yield_pct(84.567) == 84.57
    formatted = replay_mod._format_suspect_entry(
        {
            "step_id": "CMP_POLISH",
            "tool_id": "CMP-01",
            "chamber_id": "PLATEN-2",
            "p_value": 0.001,
            "p_value_fdr": 0.004,
            "yield_delta_pct": -11.2,
            "composite_adjusted": True,
            "is_significant": True,
            "residual_p_value_fdr": 0.008,
        }
    )
    assert formatted["residual_p_value_fdr"] == 0.008

    # 2. load_bad_cases_jsonl blank lines, explicit root_*, and limit clamping
    jsonl_path = tmp_path / "extra.jsonl"
    jsonl_path.write_text(
        "\n"
        + json.dumps(
            {
                "analysis_id": "A-1",
                "wafer_id": "W-1",
                "lot_id": "L-1",
                "root_step": "ETCH_MAIN",
                "root_tool": "ETCH-03",
                "root_chamber": "CH-B",
            }
        )
        + "\n"
        + json.dumps({"analysis_id": "A-2", "wafer_id": "W-2", "lot_id": "L-2"})
        + "\n",
        encoding="utf-8",
    )
    capped = replay_mod.load_bad_cases_jsonl(jsonl_path, limit=0)
    assert len(capped) == 1
    assert capped[0]["root_tool"] == "ETCH-03"
    assert len(replay_mod.load_bad_cases_jsonl(jsonl_path, limit=999)) == 2

    # 3. Missing ONNX model degrades cleanly without raising
    sdb = YmsSqliteStore(tmp_path / "onnx_missing.db")
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    monkeypatch.setattr(
        WaferOnnxClassifier,
        "get_instance",
        classmethod(lambda _cls, _cfg=None: (_ for _ in ()).throw(FileNotFoundError("no onnx"))),
    )
    res_no_onnx = replay_mod.run_bad_case_replay(
        sdb,
        ddb,
        get_settings(),
        bad_cases=[{"analysis_id": "B-1", "wafer_id": "LOT-202612-01-W01", "lot_id": "LOT-202612-01"}],
        limit=5,
    )
    assert res_no_onnx["onnx_available"] is False
    assert res_no_onnx["replayed_with_duckdb"] == 0
    assert res_no_onnx["skipped_missing_wafer"] == 1

    # 4. DuckDB/commonality generic exceptions & truth-mismatch / missing true_pattern branches
    class _StubClf:
        def predict(self, _wm, settings=None):
            return VisionPrediction(
                top1_label="Scratch",
                top1_prob=0.91,
                top2_label="Edge-Ring",
                top2_prob=0.05,
                margin=0.86,
                probabilities={"Scratch": 0.91},
                needs_vlm_review=False,
                vlm_trigger_reasons=[],
                inference_ms=1.0,
                feature_summary={},
                feature_vector=[0.0] * 28,
            )

    monkeypatch.setattr(WaferOnnxClassifier, "get_instance", classmethod(lambda _cls, _cfg=None: _StubClf()))
    monkeypatch.setattr(
        replay_mod,
        "run_lot_commonality_analysis",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("commonality failure")),
    )

    class _FakeDuckDB:
        db_path = None

        def get_wafer_record(self, wafer_id: str):
            if wafer_id == "W-ERR":
                raise RuntimeError("duckdb read error")
            if wafer_id == "W-MISMATCH":
                return {"wafer_id": wafer_id, "yield_pct": 80.0, "true_pattern": "Edge-Ring", "wafer_map": [[1, 2], [2, 1]]}
            return {"wafer_id": wafer_id, "yield_pct": 82.0, "true_pattern": None, "wafer_map": [[1, 2], [2, 1]]}

    res_mix = replay_mod.run_bad_case_replay(
        sdb,
        _FakeDuckDB(),  # type: ignore[arg-type]
        get_settings(),
        bad_cases=[
            {"analysis_id": "M-1", "wafer_id": "W-MISMATCH", "lot_id": "LOT-ERR", "predicted_pattern": "Edge-Ring"},
            {"analysis_id": "M-2", "wafer_id": "W-NOTRUTH", "lot_id": "LOT-ERR", "predicted_pattern": "Scratch"},
            {"analysis_id": "M-3", "wafer_id": "W-ERR", "lot_id": "LOT-ERR", "rejection_reason": ""},
        ],
        limit=10,
    )
    assert res_mix["replayed_with_duckdb"] == 2
    assert res_mix["skipped_missing_wafer"] == 1
    assert res_mix["truth_evaluated_count"] == 1
    assert res_mix["onnx_truth_match_count"] == 0
    assert res_mix["onnx_truth_match_rate"] == 0.0
    assert res_mix["items"][0]["onnx_matches_truth"] is False
    assert res_mix["items"][1]["onnx_matches_truth"] is None
    assert res_mix["items"][0]["replay_top_suspect"] is None


def test_round67_p1_23_replay_pitfall_pool_beyond_30_and_no_reason_leakage(tmp_path, monkeypatch) -> None:
    from app.agent.bad_case_replay import run_bad_case_replay

    db_path = tmp_path / "round67_replay_pool.db"
    sdb = YmsSqliteStore(db_path)
    missing_ddb = YmsDuckDBStore(tmp_path / "missing_replay.duckdb")
    cfg = replace(get_settings(), sqlite_path=db_path, duckdb_path=tmp_path / "missing_replay.duckdb")

    # 1. Negative / Anti-leakage: rejection_reason must NEVER leak into replay kb_query
    _seed_rejected_analysis(
        sdb,
        analysis_id="YMS-LEAK-SEED",
        wafer_id="W-LEAK-0",
        lot_id="CUSTOM_UPLOAD",
        predicted_pattern="Edge-Ring",
        step_id="ETCH_MAIN",
        tool_id="ETCH-03",
        chamber_id="CH-B",
        reason="视觉误判",
        note="仅适用于 Edge-Ring",
    )
    leak_check = run_bad_case_replay(
        sdb,
        missing_ddb,
        cfg,
        bad_cases=[
            # Different defect pattern with identical rejection_reason -> MUST NOT match Edge-Ring pitfall
            {
                "analysis_id": "EXT-DONUT-SAME-REASON",
                "wafer_id": "W-EXT-1",
                "lot_id": "CUSTOM_UPLOAD",
                "predicted_pattern": "Donut",
                "rejection_reason": "视觉误判",
            },
            # Empty pattern & tool/chamber with identical or default rejection_reason -> MUST NOT match
            {
                "analysis_id": "EXT-EMPTY-SAME-REASON",
                "wafer_id": "W-EXT-2",
                "lot_id": "CUSTOM_UPLOAD",
                "predicted_pattern": "",
                "rejection_reason": "视觉误判",
            },
            {
                "analysis_id": "EXT-EMPTY-DEFAULT-REASON",
                "wafer_id": "W-EXT-3",
                "lot_id": "CUSTOM_UPLOAD",
                "predicted_pattern": "",
                "rejection_reason": "",
            },
            # True match on pre-review signals (Edge-Ring / ETCH-03 / CH-B) despite DIFFERENT rejection_reason -> MUST match
            {
                "analysis_id": "EXT-MATCH-DIFF-REASON",
                "wafer_id": "W-EXT-4",
                "lot_id": "CUSTOM_UPLOAD",
                "predicted_pattern": "Edge-Ring",
                "root_step": "ETCH_MAIN",
                "root_tool": "ETCH-03",
                "root_chamber": "CH-B",
                "rejection_reason": "工艺建议不准确",
            },
        ],
        limit=20,
    )
    leak_by_id = {it["analysis_id"]: it for it in leak_check["items"]}
    assert leak_by_id["EXT-DONUT-SAME-REASON"]["pitfall_injected"] is False
    assert leak_by_id["EXT-DONUT-SAME-REASON"]["pitfall_evidence_ids"] == []
    assert leak_by_id["EXT-EMPTY-SAME-REASON"]["pitfall_injected"] is False
    assert leak_by_id["EXT-EMPTY-DEFAULT-REASON"]["pitfall_injected"] is False
    assert leak_by_id["EXT-MATCH-DIFF-REASON"]["pitfall_injected"] is True
    assert "PITFALL-LEAK-SEED" in leak_by_id["EXT-MATCH-DIFF-REASON"]["pitfall_evidence_ids"]
    assert leak_check["pitfall_injected_count"] == 1
    assert leak_check["pitfall_injection_rate"] == 0.25

    # 2. Boundary / Scale > 30: older pitfalls beyond rank #30 must remain in pitfall pool (no 30-row truncation)
    pool_db = tmp_path / "round67_pool_36.db"
    pool_sdb = YmsSqliteStore(pool_db)
    pool_cfg = replace(get_settings(), sqlite_path=pool_db, duckdb_path=tmp_path / "missing_replay.duckdb")

    # Insert 4 older Donut rejected analyses (timestamps earlier than the 32 newer Edge-Ring ones)
    donut_ids = [f"YMS-OLD-DONUT-{i:02d}" for i in range(1, 5)]
    for i, aid in enumerate(donut_ids, start=1):
        _seed_rejected_analysis(
            pool_sdb,
            analysis_id=aid,
            wafer_id=f"W-DONUT-{i:02d}",
            lot_id="CUSTOM_UPLOAD",
            predicted_pattern="Donut",
            step_id="LITHO_DUV",
            tool_id="SCAN-04",
            chamber_id="STAGE-1",
            reason="工艺建议不准确",
        )
    for i in range(1, 33):
        _seed_rejected_analysis(
            pool_sdb,
            analysis_id=f"YMS-NEW-RING-{i:02d}",
            wafer_id=f"W-RING-{i:02d}",
            lot_id="CUSTOM_UPLOAD",
            predicted_pattern="Edge-Ring",
            step_id="ETCH_MAIN",
            tool_id="ETCH-03",
            chamber_id="CH-B",
            reason="视觉误判",
        )

    # Pin explicit updated_at ordering so the 4 Donut rows sit strictly at ranks #33..#36 (past old limit=30)
    with pool_sdb._session() as conn:
        for i, aid in enumerate(donut_ids, start=1):
            ts = f"2026-12-20T00:{i:02d}:00+00:00"
            conn.execute("UPDATE analyses SET created_at = ?, updated_at = ? WHERE analysis_id = ?", (ts, ts, aid))
        for i in range(1, 33):
            ts = f"2026-12-25T01:{i:02d}:00+00:00"
            conn.execute(
                "UPDATE analyses SET created_at = ?, updated_at = ? WHERE analysis_id = ?",
                (ts, ts, f"YMS-NEW-RING-{i:02d}"),
            )

    # Direct RAG pitfall retrieval also sees older Donut pitfalls beyond #30
    direct_pitfalls = search_rejected_pitfalls(
        query="Donut SCAN-04 STAGE-1",
        defect_type="Donut",
        sqlite_store=pool_sdb,
        top_k=2,
    )
    assert len(direct_pitfalls) == 2
    assert all(p["defect_type"] == "Donut" for p in direct_pitfalls)

    # Replay with limit=50 covers all 36 bad cases and injects Donut pitfalls for all 4 older items
    replay_36 = run_bad_case_replay(pool_sdb, missing_ddb, pool_cfg, limit=50)
    assert replay_36["total_bad_cases"] == 36
    assert replay_36["pitfall_injected_count"] == 36
    assert replay_36["pitfall_injection_rate"] == 1.0
    by_id_36 = {it["analysis_id"]: it for it in replay_36["items"]}
    expected_donut_eids = {f"PITFALL-{aid.removeprefix('YMS-')}" for aid in donut_ids}
    for aid in donut_ids:
        assert by_id_36[aid]["pitfall_injected"] is True
        assert by_id_36[aid]["pitfall_evidence_ids"]
        assert set(by_id_36[aid]["pitfall_evidence_ids"]).issubset(expected_donut_eids)

    # 3. Write -> Read-Back via FastAPI endpoint: reject a new Scratch analysis & verify API replay sees all 37
    monkeypatch.setattr(main_mod, "get_settings", lambda: pool_cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: pool_sdb)
    monkeypatch.setattr(main_mod.YmsDuckDBStore, "from_settings", lambda _cfg=None: missing_ddb)
    client = TestClient(app)

    pool_sdb.save_analysis(
        analysis_id="YMS-SCRATCH-37",
        wafer_id="W-SCRATCH-37",
        lot_id="CUSTOM_UPLOAD",
        vision_route="onnx_only",
        final_pattern="Scratch",
        yield_pct=77.5,
        status="pending_review",
        report={
            "defect_pattern": "Scratch",
            "executive_summary": "CMP-01 PLATEN-2 划伤误判",
            "root_cause_hypotheses": [{"step_id": "CMP_POLISH", "tool_id": "CMP-01", "chamber_id": "PLATEN-2"}],
        },
        trace=[],
        usage={},
    )
    rej_resp = client.post(
        "/api/yms/analyses/YMS-SCRATCH-37/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判", "reviewer_note": "实为随机颗粒"},
    )
    assert rej_resp.status_code == 200

    api_replay = client.get("/api/yms/analyses/bad-cases/replay?limit=50")
    assert api_replay.status_code == 200
    api_body = api_replay.json()
    assert api_body["total_bad_cases"] == 37
    assert api_body["pitfall_injected_count"] == 37
    api_by_id = {it["analysis_id"]: it for it in api_body["items"]}
    assert "PITFALL-SCRATCH-37" in api_by_id["YMS-SCRATCH-37"]["pitfall_evidence_ids"]
    for aid in donut_ids:
        assert api_by_id[aid]["pitfall_injected"] is True
        assert set(api_by_id[aid]["pitfall_evidence_ids"]).issubset(expected_donut_eids)


def test_round75_p2_19_composite_truth_replay_scoring(tmp_path, monkeypatch) -> None:
    from app.agent import bad_case_replay as replay_mod
    from app.vision.onnx_infer import VisionPrediction, WaferOnnxClassifier

    # 1. Unit Happy / Boundary / Negative checks for _split_pattern_components & _onnx_matches_ground_truth
    assert replay_mod._split_pattern_components("Edge-Ring+Scratch") == ["Edge-Ring", "Scratch"]
    assert replay_mod._split_pattern_components(" Edge-Ring + Scratch ") == ["Edge-Ring", "Scratch"]
    assert replay_mod._split_pattern_components(" + ") == []
    assert replay_mod._split_pattern_components(None) == []

    # Composite truth matches either constituent component (single-label ONNX)
    assert replay_mod._onnx_matches_ground_truth("Edge-Ring", "Edge-Ring+Scratch") == (True, True)
    assert replay_mod._onnx_matches_ground_truth("Scratch", "Edge-Ring+Scratch") == (True, True)
    assert replay_mod._onnx_matches_ground_truth("edge-ring", "Edge-Ring + Scratch") == (True, True)
    # Negative: unrelated class, 'none', blank prediction, or partial substring MUST NOT match
    assert replay_mod._onnx_matches_ground_truth("Random", "Edge-Ring+Scratch") == (False, True)
    assert replay_mod._onnx_matches_ground_truth("none", "Edge-Ring+Scratch") == (False, True)
    assert replay_mod._onnx_matches_ground_truth("", "Edge-Ring+Scratch") == (False, True)
    assert replay_mod._onnx_matches_ground_truth("Edge", "Edge-Ring+Scratch") == (False, True)
    assert replay_mod._onnx_matches_ground_truth("Loc", "Edge-Loc+Scratch") == (False, True)
    # Single-label truth & separator-only/empty truth boundaries
    assert replay_mod._onnx_matches_ground_truth("Edge-Ring", "Edge-Ring") == (True, False)
    assert replay_mod._onnx_matches_ground_truth("Scratch", "Edge-Ring") == (False, False)
    assert replay_mod._onnx_matches_ground_truth("Edge-Ring", " + ") == (None, False)
    assert replay_mod._onnx_matches_ground_truth("Edge-Ring", None) == (None, False)

    # 2. Controlled replay batch: composite primary hit, composite secondary hit, composite miss,
    #    substring trap ('Loc' vs 'Edge-Loc+Scratch'), and malformed '+' truth (excluded from denominator)
    class _CompositeStubClf:
        def __init__(self, labels: list[str]) -> None:
            self._labels = list(labels)
            self._idx = 0

        def predict(self, _wm, settings=None):
            lbl = self._labels[self._idx]
            self._idx += 1
            return VisionPrediction(
                top1_label=lbl,
                top1_prob=0.82,
                top2_label="Scratch" if lbl != "Scratch" else "Edge-Ring",
                top2_prob=0.12,
                margin=0.70,
                probabilities={lbl: 0.82},
                needs_vlm_review=True,
                vlm_trigger_reasons=["composite_suspected"],
                inference_ms=1.0,
                feature_summary={},
                feature_vector=[0.0] * 28,
            )

    class _CompositeDuckDB:
        db_path = None
        _records = {
            "W-COMP-PRI": {"wafer_id": "W-COMP-PRI", "yield_pct": 72.0, "true_pattern": "Edge-Ring+Scratch", "wafer_map": [[1, 2], [2, 1]]},
            "W-COMP-SEC": {"wafer_id": "W-COMP-SEC", "yield_pct": 74.0, "true_pattern": " Edge-Ring + Scratch ", "wafer_map": [[1, 2], [2, 1]]},
            "W-COMP-MISS": {"wafer_id": "W-COMP-MISS", "yield_pct": 75.0, "true_pattern": "Edge-Ring+Scratch", "wafer_map": [[1, 2], [2, 1]]},
            "W-SUBSTR-TRAP": {"wafer_id": "W-SUBSTR-TRAP", "yield_pct": 80.0, "true_pattern": "Edge-Loc+Scratch", "wafer_map": [[1, 2], [2, 1]]},
            "W-PLUS-ONLY": {"wafer_id": "W-PLUS-ONLY", "yield_pct": 81.0, "true_pattern": " + ", "wafer_map": [[1, 2], [2, 1]]},
        }

        def get_wafer_records_batch(self, wafer_ids: list[str]):
            return {wid: self._records.get(wid) for wid in wafer_ids}

    sdb_unit = YmsSqliteStore(tmp_path / "r75_unit.db")
    stub_clf = _CompositeStubClf(["Edge-Ring", "Scratch", "Random", "Loc", "Edge-Ring"])
    monkeypatch.setattr(WaferOnnxClassifier, "get_instance", classmethod(lambda _cls, _cfg=None: stub_clf))

    batch_res = replay_mod.run_bad_case_replay(
        sdb_unit,
        _CompositeDuckDB(),  # type: ignore[arg-type]
        get_settings(),
        bad_cases=[
            {"analysis_id": "C-1", "wafer_id": "W-COMP-PRI", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Random"},
            {"analysis_id": "C-2", "wafer_id": "W-COMP-SEC", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Random"},
            {"analysis_id": "C-3", "wafer_id": "W-COMP-MISS", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Edge-Ring"},
            {"analysis_id": "C-4", "wafer_id": "W-SUBSTR-TRAP", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Edge-Loc"},
            {"analysis_id": "C-5", "wafer_id": "W-PLUS-ONLY", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Edge-Ring"},
        ],
        limit=10,
    )
    by_aid = {it["analysis_id"]: it for it in batch_res["items"]}
    assert batch_res["truth_evaluated_count"] == 4
    assert batch_res["onnx_truth_match_count"] == 2
    assert batch_res["onnx_truth_match_rate"] == 0.5
    assert by_aid["C-1"]["onnx_matches_truth"] is True and by_aid["C-1"]["truth_is_composite"] is True
    assert by_aid["C-2"]["onnx_matches_truth"] is True and by_aid["C-2"]["true_pattern"] == "Edge-Ring+Scratch"
    assert by_aid["C-3"]["onnx_matches_truth"] is False and by_aid["C-3"]["truth_is_composite"] is True
    assert by_aid["C-4"]["onnx_matches_truth"] is False and by_aid["C-4"]["truth_is_composite"] is True
    assert by_aid["C-5"]["onnx_matches_truth"] is None and by_aid["C-5"]["true_pattern"] is None
    json.dumps(batch_res, allow_nan=False)

    # 3. Write -> Read-Back E2E on real DuckDB composite wafer (LOT-202612-05, true_pattern='Edge-Ring+Scratch')
    monkeypatch.undo()
    real_ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    lot05_wafers = real_ddb.list_wafers("LOT-202612-05")
    comp_wafer = next((w for w in lot05_wafers if "+" in str(w.get("true_pattern") or "")), None)
    assert comp_wafer is not None, "Expected at least one composite wafer in LOT-202612-05"
    comp_wid = comp_wafer["wafer_id"]
    comp_truth = str(comp_wafer["true_pattern"])
    comp_parts = [p.strip() for p in comp_truth.split("+") if p.strip()]
    assert len(comp_parts) == 2

    db_live = tmp_path / "r75_live_comp.db"
    sdb_live = YmsSqliteStore(db_live)
    cfg_live = replace(get_settings(), sqlite_path=db_live)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb_live)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg_live)

    sdb_live.save_analysis(
        analysis_id="YMS-R75-COMP-LIVE",
        wafer_id=comp_wid,
        lot_id="LOT-202612-05",
        vision_route="onnx_only",
        final_pattern="Random",
        yield_pct=71.5,
        status="pending_review",
        report={
            "defect_pattern": "Random",
            "is_composite": False,
            "severity": "critical",
            "executive_summary": "误判复合缺陷晶圆为 Random",
            "root_cause_hypotheses": [],
            "cited_evidence_ids": ["ONNX-01"],
        },
        trace=[],
        usage={},
    )
    client = TestClient(app)
    rej = client.post(
        "/api/yms/analyses/YMS-R75-COMP-LIVE/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判", "reviewer_note": "实为复合缺陷"},
    )
    assert rej.status_code == 200

    api_replay = client.get("/api/yms/analyses/bad-cases/replay?limit=10")
    assert api_replay.status_code == 200
    body = api_replay.json()
    item = next(it for it in body["items"] if it["analysis_id"] == "YMS-R75-COMP-LIVE")
    assert item["true_pattern"] == comp_truth
    assert item["truth_is_composite"] is True
    expected_match = item["replay_pattern"] in comp_parts
    assert item["onnx_matches_truth"] is expected_match
    assert body["truth_evaluated_count"] == 1
    assert body["onnx_truth_match_count"] == (1 if expected_match else 0)


def test_round83_p1_30_bad_case_replay_zero_byte_and_corrupt_duckdb_no_n_plus_1(tmp_path, monkeypatch) -> None:
    """Round 83 (YMS-P1-30): detect 0-byte/corrupt DuckDB accurately & eliminate N+1 duckdb.Error exception storms."""
    import duckdb
    from app.agent import bad_case_replay as replay_mod

    db_path = tmp_path / "r83_replay.db"
    sdb = YmsSqliteStore(db_path)
    for idx, (lot_id, wid) in enumerate(
        (
            ("LOT-202612-01", "LOT-202612-01-W01"),
            ("LOT-202612-01", "LOT-202612-01-W02"),
            ("LOT-202612-02", "LOT-202612-02-W01"),
            ("LOT-202612-03", "LOT-202612-03-W01"),
            ("LOT-202612-03", "LOT-202612-03-W02"),
        ),
        start=1,
    ):
        _seed_rejected_analysis(
            sdb,
            analysis_id=f"YMS-R83-BC-{idx:02d}",
            wafer_id=wid,
            lot_id=lot_id,
            predicted_pattern="Edge-Ring",
            step_id="ETCH_MAIN",
            tool_id="ETCH-03",
            chamber_id="CH-B",
            reason="视觉误判",
            note="实为边缘工艺漂移",
        )

    # 1. Zero-byte and corrupted garbage DuckDB files:
    #    - is_ready() MUST be False
    #    - zero-byte makes 0 DuckDB calls; corrupt non-empty fails O(1) in batch (1 call) with 0 N+1 per-wafer/commonality calls
    zero_ddb_path = tmp_path / "zero_replay.duckdb"
    zero_ddb_path.write_bytes(b"")

    corrupt_ddb_path = tmp_path / "corrupt_replay.duckdb"
    corrupt_ddb_path.write_bytes(b"not-a-valid-duckdb-file-corrupted-bytes" * 4)

    for label, bad_path, expected_batch_calls in (
        ("zero_byte", zero_ddb_path, 0),
        ("corrupt_bytes", corrupt_ddb_path, 1),
    ):
        bad_ddb = YmsDuckDBStore(bad_path)
        assert bad_ddb.is_ready() is False, f"{label} should not be ready"

        orig_batch = bad_ddb.get_wafer_records_batch
        batch_calls = 0
        single_calls = 0
        comm_calls = 0

        def _count_batch(wids, _orig=orig_batch, _lbl=label):
            nonlocal batch_calls
            batch_calls += 1
            if _lbl == "zero_byte":
                raise AssertionError("Batch getter should not be called on zero_byte DuckDB")
            return _orig(wids)

        def _count_single(wid, _lbl=label):
            nonlocal single_calls
            single_calls += 1
            raise AssertionError(f"Single getter should not be called on {_lbl} DuckDB (no N+1 fallback)")

        def _count_comm(*_a, _lbl=label, **_kw):
            nonlocal comm_calls
            comm_calls += 1
            raise AssertionError(f"Commonality should not be called on {_lbl} DuckDB")

        monkeypatch.setattr(bad_ddb, "get_wafer_records_batch", _count_batch)
        monkeypatch.setattr(bad_ddb, "get_wafer_record", _count_single)
        monkeypatch.setattr(replay_mod, "run_lot_commonality_analysis", _count_comm)

        bad_cfg = replace(get_settings(), sqlite_path=db_path, duckdb_path=bad_path)
        empty_res = replay_mod.run_bad_case_replay(sdb, bad_ddb, bad_cfg, bad_cases=[], limit=10)
        assert empty_res["duckdb_available"] is False
        assert empty_res["total_bad_cases"] == 0

        pop_res = replay_mod.run_bad_case_replay(sdb, bad_ddb, bad_cfg, limit=20)
        assert pop_res["duckdb_available"] is False
        assert pop_res["total_bad_cases"] == 5
        assert pop_res["replayed_with_duckdb"] == 0
        assert pop_res["skipped_missing_wafer"] == 5
        assert pop_res["pitfall_injected_count"] == 5
        assert batch_calls == expected_batch_calls
        assert single_calls == 0
        assert comm_calls == 0
        json.dumps(pop_res, allow_nan=False)

    # 2. Mid-run duckdb.Error circuit breaker:
    #    If DuckDB fails with duckdb.Error during batch fetch, MUST trip duckdb_available=False immediately
    #    with 0 per-wafer N+1 retries and 0 commonality retries.
    mid_batch_calls = 0
    mid_single_calls = 0
    mid_comm_calls = 0

    class _MidFailBatchDuckDB:
        db_path = None

        def is_ready(self) -> bool:
            return True

        def get_wafer_records_batch(self, wafer_ids: list[str]):
            nonlocal mid_batch_calls
            mid_batch_calls += 1
            raise duckdb.IOException("simulated corrupted DuckDB page during batch read")

        def get_wafer_record(self, wafer_id: str):
            nonlocal mid_single_calls
            mid_single_calls += 1
            raise AssertionError("Must not fall back to N+1 get_wafer_record after duckdb.Error")

    def _fail_comm_should_not_run(*_a, **_kw):
        nonlocal mid_comm_calls
        mid_comm_calls += 1
        raise AssertionError("Must not run commonality after batch duckdb.Error tripped duckdb_available=False")

    monkeypatch.setattr(replay_mod, "run_lot_commonality_analysis", _fail_comm_should_not_run)
    mid_res = replay_mod.run_bad_case_replay(sdb, _MidFailBatchDuckDB(), get_settings(), limit=20)  # type: ignore[arg-type]
    assert mid_res["duckdb_available"] is False
    assert mid_res["total_bad_cases"] == 5
    assert mid_res["replayed_with_duckdb"] == 0
    assert mid_res["pitfall_injected_count"] == 5
    assert mid_batch_calls == 1
    assert mid_single_calls == 0
    assert mid_comm_calls == 0

    # 3. Mid-run duckdb.CatalogException in commonality on lot #1 immediately short-circuits remaining lots
    comm_fail_calls = 0

    class _MidFailCommDuckDB:
        db_path = None

        def is_ready(self) -> bool:
            return True

        def get_wafer_records_batch(self, wafer_ids: list[str]):
            return {wid: None for wid in wafer_ids}

    def _comm_raises_catalog(*_a, **_kw):
        nonlocal comm_fail_calls
        comm_fail_calls += 1
        raise duckdb.CatalogException("Table with name v_wafer_summary does not exist!")

    monkeypatch.setattr(replay_mod, "run_lot_commonality_analysis", _comm_raises_catalog)
    comm_fail_res = replay_mod.run_bad_case_replay(sdb, _MidFailCommDuckDB(), get_settings(), limit=20)  # type: ignore[arg-type]
    assert comm_fail_res["duckdb_available"] is False
    assert comm_fail_calls == 1

    # 4. Write -> Read-Back via FastAPI endpoint against corrupt DuckDB + recovery on healthy DuckDB
    monkeypatch.undo()
    corrupt_ddb_live = YmsDuckDBStore(corrupt_ddb_path)
    corrupt_cfg_live = replace(get_settings(), sqlite_path=db_path, duckdb_path=corrupt_ddb_path)
    monkeypatch.setattr(main_mod, "get_settings", lambda: corrupt_cfg_live)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    monkeypatch.setattr(main_mod.YmsDuckDBStore, "from_settings", lambda _c=None: corrupt_ddb_live)

    client = TestClient(app)
    sdb.save_analysis(
        analysis_id="YMS-R83-API-REJ",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "ETCH-03 CH-B 测试样本",
            "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}],
        },
        trace=[],
        usage={},
    )
    assert client.post(
        "/api/yms/analyses/YMS-R83-API-REJ/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判"},
    ).status_code == 200

    api_corrupt = client.get("/api/yms/analyses/bad-cases/replay?limit=20")
    assert api_corrupt.status_code == 200
    body_corrupt = api_corrupt.json()
    assert body_corrupt["duckdb_available"] is False
    assert body_corrupt["total_bad_cases"] == 6
    assert body_corrupt["replayed_with_duckdb"] == 0
    assert body_corrupt["pitfall_injected_count"] == 6
    assert any(it["analysis_id"] == "YMS-R83-API-REJ" and it["pitfall_injected"] is True for it in body_corrupt["items"])

    # Healthy DuckDB recovery check
    real_ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    assert real_ddb.is_ready() is True
    healthy_cfg = replace(get_settings(), sqlite_path=db_path)
    monkeypatch.setattr(main_mod, "get_settings", lambda: healthy_cfg)
    monkeypatch.setattr(main_mod.YmsDuckDBStore, "from_settings", lambda _c=None: real_ddb)
    api_healthy = client.get("/api/yms/analyses/bad-cases/replay?limit=20")
    assert api_healthy.status_code == 200
    body_healthy = api_healthy.json()
    assert body_healthy["duckdb_available"] is True
    assert body_healthy["replayed_with_duckdb"] >= 1


def test_round95_p2_23_corrupt_onnx_resilience_and_composite_pattern_changed(tmp_path, monkeypatch) -> None:
    """Round 95 (YMS-P2-23): corrupt/0-byte ONNX never 500s & composite pattern_changed matches ground-truth semantics."""
    from app.agent import bad_case_replay as replay_mod
    from app.vision.onnx_infer import VisionPrediction, WaferOnnxClassifier

    # 1. Unit Happy / Boundary / Negative for _has_pattern_changed
    assert replay_mod._has_pattern_changed("Edge-Ring", "Edge-Ring") is False
    assert replay_mod._has_pattern_changed("Edge-Ring", " edge-ring ") is False
    assert replay_mod._has_pattern_changed("Edge-Ring", "Scratch") is True
    # Composite original patterns: matching any constituent component is NOT a pattern change
    assert replay_mod._has_pattern_changed("Edge-Ring", "Edge-Ring+Scratch") is False
    assert replay_mod._has_pattern_changed("Scratch", " Edge-Ring + Scratch ") is False
    assert replay_mod._has_pattern_changed("edge-ring", "Edge-Ring+Scratch") is False
    # Composite mismatch & partial substring trap MUST count as changed
    assert replay_mod._has_pattern_changed("Random", "Edge-Ring+Scratch") is True
    assert replay_mod._has_pattern_changed("none", "Edge-Ring+Scratch") is True
    assert replay_mod._has_pattern_changed("Loc", "Edge-Loc+Scratch") is True
    assert replay_mod._has_pattern_changed("Edge", "Edge-Ring+Scratch") is True
    # Empty / separator-only boundaries never falsely claim a pattern change
    assert replay_mod._has_pattern_changed("Edge-Ring", "") is False
    assert replay_mod._has_pattern_changed("Edge-Ring", " + ") is False
    assert replay_mod._has_pattern_changed("Edge-Ring", None) is False
    assert replay_mod._has_pattern_changed("", "Edge-Ring+Scratch") is False
    assert replay_mod._has_pattern_changed(None, "Edge-Ring") is False

    # 2. Controlled replay batch: composite pattern_changed & onnx_matches_truth stay strictly aligned
    class _FixedLabelClf:
        def __init__(self, labels: list[str]) -> None:
            self._labels = list(labels)
            self._idx = 0

        def predict(self, _wm, settings=None):
            lbl = self._labels[self._idx]
            self._idx += 1
            return VisionPrediction(
                top1_label=lbl,
                top1_prob=0.84,
                top2_label="Scratch" if lbl != "Scratch" else "Edge-Ring",
                top2_prob=0.11,
                margin=0.73,
                probabilities={lbl: 0.84},
                needs_vlm_review=True,
                vlm_trigger_reasons=["composite_suspected"],
                inference_ms=1.0,
                feature_summary={},
                feature_vector=[0.0] * 28,
            )

    class _CompBatchDuckDB:
        db_path = None
        _records = {
            "W-1": {"wafer_id": "W-1", "yield_pct": 72.0, "true_pattern": "Edge-Ring+Scratch", "wafer_map": [[1, 2], [2, 1]]},
            "W-2": {"wafer_id": "W-2", "yield_pct": 74.0, "true_pattern": "Edge-Ring+Scratch", "wafer_map": [[1, 2], [2, 1]]},
            "W-3": {"wafer_id": "W-3", "yield_pct": 75.0, "true_pattern": "Edge-Ring+Scratch", "wafer_map": [[1, 2], [2, 1]]},
            "W-4": {"wafer_id": "W-4", "yield_pct": 78.0, "true_pattern": "Edge-Loc+Scratch", "wafer_map": [[1, 2], [2, 1]]},
            "W-5": {"wafer_id": "W-5", "yield_pct": 80.0, "true_pattern": "Edge-Ring", "wafer_map": [[1, 2], [2, 1]]},
        }

        def get_wafer_records_batch(self, wafer_ids: list[str]):
            return {wid: self._records.get(wid) for wid in wafer_ids}

    sdb_unit = YmsSqliteStore(tmp_path / "r95_unit.db")
    stub_clf = _FixedLabelClf(["Edge-Ring", "Scratch", "Random", "Loc", "Edge-Ring"])
    monkeypatch.setattr(WaferOnnxClassifier, "get_instance", classmethod(lambda _cls, _cfg=None: stub_clf))

    batch_res = replay_mod.run_bad_case_replay(
        sdb_unit,
        _CompBatchDuckDB(),  # type: ignore[arg-type]
        get_settings(),
        bad_cases=[
            {"analysis_id": "P-1", "wafer_id": "W-1", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Edge-Ring+Scratch"},
            {"analysis_id": "P-2", "wafer_id": "W-2", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": " Edge-Ring + Scratch "},
            {"analysis_id": "P-3", "wafer_id": "W-3", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Edge-Ring+Scratch"},
            {"analysis_id": "P-4", "wafer_id": "W-4", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Edge-Loc+Scratch"},
            {"analysis_id": "P-5", "wafer_id": "W-5", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": " + "},
        ],
        limit=10,
    )
    by_id = {it["analysis_id"]: it for it in batch_res["items"]}
    assert by_id["P-1"]["pattern_changed"] is False and by_id["P-1"]["onnx_matches_truth"] is True
    assert by_id["P-2"]["pattern_changed"] is False and by_id["P-2"]["onnx_matches_truth"] is True
    assert by_id["P-3"]["pattern_changed"] is True and by_id["P-3"]["onnx_matches_truth"] is False
    assert by_id["P-4"]["pattern_changed"] is True and by_id["P-4"]["onnx_matches_truth"] is False
    assert by_id["P-5"]["pattern_changed"] is False and by_id["P-5"]["onnx_matches_truth"] is True
    assert batch_res["pattern_changed_count"] == 2
    json.dumps(batch_res, allow_nan=False)

    # 3. Runtime predict() raising an ONNX-style custom Exception (not RuntimeError) degrades cleanly per wafer
    class _OrtStyleError(Exception):
        pass

    class _CrashingPredictClf:
        def predict(self, _wm, settings=None):
            raise _OrtStyleError("simulated onnxruntime InvalidArgument")

    monkeypatch.setattr(WaferOnnxClassifier, "get_instance", classmethod(lambda _cls, _cfg=None: _CrashingPredictClf()))
    crash_res = replay_mod.run_bad_case_replay(
        sdb_unit,
        _CompBatchDuckDB(),  # type: ignore[arg-type]
        get_settings(),
        bad_cases=[{"analysis_id": "E-1", "wafer_id": "W-1", "lot_id": "CUSTOM_UPLOAD", "predicted_pattern": "Edge-Ring"}],
        limit=5,
    )
    assert crash_res["onnx_available"] is True
    assert crash_res["replayed_with_duckdb"] == 0
    assert crash_res["skipped_missing_wafer"] == 1

    # 4. Real 0-byte & corrupted ONNX files degrade cleanly (both empty & populated replay + FastAPI HTTP 200)
    monkeypatch.undo()
    real_ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    db_corrupt = tmp_path / "r95_corrupt_onnx.db"
    sdb_corrupt = YmsSqliteStore(db_corrupt)
    _seed_rejected_analysis(
        sdb_corrupt,
        analysis_id="YMS-R95-CORRUPT-1",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        predicted_pattern="Scratch",
        step_id="CMP_POLISH",
        tool_id="CMP-01",
        chamber_id="PLATEN-2",
        reason="视觉误判",
        note="实为 Edge-Ring",
    )

    zero_onnx = tmp_path / "zero_model.onnx"
    zero_onnx.write_bytes(b"")
    corrupt_onnx = tmp_path / "corrupt_model.onnx"
    corrupt_onnx.write_bytes(b"not-a-valid-onnx-protobuf-payload" * 16)

    for bad_onnx_path in (zero_onnx, corrupt_onnx):
        bad_cfg = replace(get_settings(), sqlite_path=db_corrupt, onnx_model_path=bad_onnx_path)
        empty_res = replay_mod.run_bad_case_replay(sdb_corrupt, real_ddb, bad_cfg, bad_cases=[], limit=10)
        assert empty_res["onnx_available"] is False
        assert empty_res["total_bad_cases"] == 0

        pop_res = replay_mod.run_bad_case_replay(sdb_corrupt, real_ddb, bad_cfg, limit=10)
        assert pop_res["onnx_available"] is False
        assert pop_res["duckdb_available"] is True
        assert pop_res["total_bad_cases"] == 1
        assert pop_res["replayed_with_duckdb"] == 0
        assert pop_res["skipped_missing_wafer"] == 1
        assert pop_res["pitfall_injected_count"] == 1
        item0 = pop_res["items"][0]
        assert item0["replay_top_suspect"]["tool_id"] == "ETCH-03"
        assert item0["replay_top_suspect"]["chamber_id"] == "CH-B"
        json.dumps(pop_res, allow_nan=False)

    # Write -> Read-Back via FastAPI with corrupt ONNX (must return HTTP 200, never 500)
    corrupt_api_cfg = replace(get_settings(), sqlite_path=db_corrupt, onnx_model_path=corrupt_onnx)
    monkeypatch.setattr(main_mod, "get_settings", lambda: corrupt_api_cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb_corrupt)
    monkeypatch.setattr(main_mod.YmsDuckDBStore, "from_settings", lambda _c=None: real_ddb)

    client = TestClient(app)
    lot05_wafers = real_ddb.list_wafers("LOT-202612-05")
    comp_wafer = next(w for w in lot05_wafers if "+" in str(w.get("true_pattern") or ""))
    comp_wid = comp_wafer["wafer_id"]
    comp_truth = str(comp_wafer["true_pattern"])

    sdb_corrupt.save_analysis(
        analysis_id="YMS-R95-COMP-API",
        wafer_id=comp_wid,
        lot_id="LOT-202612-05",
        vision_route="vlm_reviewed",
        final_pattern=comp_truth,
        yield_pct=73.0,
        status="pending_review",
        report={
            "defect_pattern": comp_truth,
            "is_composite": True,
            "severity": "critical",
            "executive_summary": "复合缺陷测试样本",
            "root_cause_hypotheses": [],
            "cited_evidence_ids": ["ONNX-01"],
        },
        trace=[],
        usage={},
    )
    assert client.post(
        "/api/yms/analyses/YMS-R95-COMP-API/review",
        json={"decision": "rejected", "rejection_reason": "工艺建议不准确"},
    ).status_code == 200

    corrupt_http = client.get("/api/yms/analyses/bad-cases/replay?limit=10")
    assert corrupt_http.status_code == 200
    corrupt_body = corrupt_http.json()
    assert corrupt_body["onnx_available"] is False
    assert corrupt_body["total_bad_cases"] == 2
    assert any(it["analysis_id"] == "YMS-R95-COMP-API" for it in corrupt_body["items"])

    # Healthy ONNX read-back: composite original_pattern == true_pattern -> pattern_changed strictly mirrors (not onnx_matches_truth)
    healthy_api_cfg = replace(get_settings(), sqlite_path=db_corrupt)
    monkeypatch.setattr(main_mod, "get_settings", lambda: healthy_api_cfg)
    healthy_http = client.get("/api/yms/analyses/bad-cases/replay?limit=10")
    assert healthy_http.status_code == 200
    healthy_body = healthy_http.json()
    assert healthy_body["onnx_available"] is True
    comp_item = next(it for it in healthy_body["items"] if it["analysis_id"] == "YMS-R95-COMP-API")
    assert comp_item["original_pattern"] == comp_truth
    assert comp_item["true_pattern"] == comp_truth
    assert comp_item["truth_is_composite"] is True
    assert comp_item["pattern_changed"] is (not comp_item["onnx_matches_truth"])




