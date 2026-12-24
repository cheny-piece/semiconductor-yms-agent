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
