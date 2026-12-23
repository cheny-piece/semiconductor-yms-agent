from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.agent.verifier import verify_report
from app.analytics.commonality import run_lot_commonality_analysis
from app.analytics.duckdb_store import YmsDuckDBStore
from app.analytics.sql_guard import SqlGuardError, validate_and_rewrite_sql
from app.config import get_settings
from app.db.sqlite_store import YmsSqliteStore
from app.main import app
from app.vision.features import DEFECT_CLASSES, extract_wafer_features, parse_wafer_csv
from app.vision.onnx_infer import WaferOnnxClassifier
from app.vision.synthetic import generate_synthetic_wafer


def test_wafer_feature_extraction_and_csv_parser() -> None:
    rng = np.random.default_rng(7)
    wm = generate_synthetic_wafer("Edge-Ring", rng=rng, size=32)
    vec, summary = extract_wafer_features(wm)
    assert vec.shape == (28,)
    assert summary["total_valid_dies"] > 500
    assert summary["radial_ring_fail_rates"][4] > summary["radial_ring_fail_rates"][0]

    # Coordinate CSV parsing
    csv_coord = "x,y,status\n0,0,1\n1,0,2\n0,1,1\n1,1,1\n"
    grid = parse_wafer_csv(csv_coord)
    assert grid.shape == (2, 2)
    assert int((grid == 2).sum()) == 1


def test_onnx_classifier_latency_and_accuracy() -> None:
    clf = WaferOnnxClassifier.get_instance()
    ddb = YmsDuckDBStore.from_settings()
    # Validate latency and valid class probabilities on real DuckDB demo wafers
    sample_wids = [
        "LOT-202612-01-W01",
        "LOT-202612-02-W01",
        "LOT-202612-03-W01",
        "LOT-202612-04-W01",
        "LOT-202612-06-W01",
    ]
    hits = 0
    for wid in sample_wids:
        rec = ddb.get_wafer_record(wid)
        assert rec is not None
        wm = np.asarray(rec["wafer_map"], dtype=np.uint8)
        pred = clf.predict(wm)
        assert pred.top1_label in DEFECT_CLASSES
        assert pred.inference_ms < 200.0
        if pred.top1_label == rec["true_pattern"]:
            hits += 1
    assert hits >= 4


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE wafers",
        "DELETE FROM v_wafer_summary",
        "UPDATE v_wafer_summary SET yield_pct = 100",
        "INSERT INTO v_wafer_summary VALUES ('a')",
        "SELECT * FROM wafers",
        "SELECT * FROM v_wafer_summary; DROP TABLE wafers",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "PRAGMA database_list",
        "ATTACH 'evil.db' AS evil",
        "COPY (SELECT * FROM v_wafer_summary) TO 'out.csv'",
    ],
)
def test_sql_guard_blocks_all_malicious_queries(bad_sql: str) -> None:
    with pytest.raises(SqlGuardError):
        validate_and_rewrite_sql(bad_sql)


def test_sql_guard_allows_safe_view_select_and_enforces_limit() -> None:
    res = validate_and_rewrite_sql(
        "SELECT lot_id, AVG(yield_pct) AS avg_y FROM v_wafer_summary GROUP BY lot_id"
    )
    assert "v_wafer_summary" in res.referenced_views
    assert "LIMIT 50" in res.sql.upper()


def test_commonality_hits_ground_truth_chambers() -> None:
    ddb = YmsDuckDBStore.from_settings()
    expected = {
        "LOT-202612-01": ("ETCH_MAIN", "ETCH-03", "CH-B"),
        "LOT-202612-02": ("CVD_OXIDE", "CVD-02", "CH-A"),
        "LOT-202612-03": ("CMP_POLISH", "CMP-01", "PLATEN-2"),
        "LOT-202612-04": ("LITHO_DUV", "SCAN-04", "STAGE-1"),
    }
    for lot_id, (step_id, tool_id, chamber_id) in expected.items():
        res = run_lot_commonality_analysis(ddb, lot_id=lot_id)
        top1 = res["suspects"][0]
        assert (top1["step_id"], top1["tool_id"], top1["chamber_id"]) == (step_id, tool_id, chamber_id)
        assert top1["is_significant"] is True


def test_verifier_rejects_fabricated_evidence_id() -> None:
    fake_report = {
        "defect_pattern": "Edge-Ring",
        "is_composite": False,
        "severity": "high",
        "executive_summary": "test",
        "root_cause_hypotheses": [
            {
                "step_id": "ETCH_MAIN",
                "tool_id": "ETCH-03",
                "chamber_id": "CH-B",
                "confidence": 0.9,
                "rationale": "test",
                "evidence_ids": ["FAKE-99"],
            }
        ],
        "cited_evidence_ids": ["ONNX-01", "FAKE-99"],
        "eight_d_draft": {
            "d2_problem": "p",
            "d3_containment": ["c"],
            "d4_root_cause": "r",
            "d5_corrective_actions": ["a"],
            "d6_verification": ["v"],
        },
    }
    parsed, errors = verify_report(fake_report, {"ONNX-01", "STAT-01"})
    assert parsed is None
    assert any("FAKE-99" in e for e in errors)


def test_fastapi_health_lots_and_zero_token_fast_pass(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "yms_core_isolated.db"
    isolated_store = YmsSqliteStore(db_path)
    isolated_cfg = replace(get_settings(), sqlite_path=db_path)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: isolated_store)
    monkeypatch.setattr(main_mod, "get_settings", lambda: isolated_cfg)

    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["onnx_ready"] is True
    assert body["duckdb_ready"] is True

    lots = client.get("/api/yms/lots").json()["lots"]
    assert len(lots) == 6

    # Normal lot wafer should hit 0-token fast pass and persist into isolated tmp_path store
    wafers = client.get("/api/yms/lots/LOT-202612-06/wafers").json()["wafers"]
    wid = wafers[0]["wafer_id"]
    with client.stream("POST", "/api/yms/analyses/stream", json={"wafer_id": wid}) as resp:
        assert resp.status_code == 200
        raw = "".join(resp.iter_text())
    assert "event: classify" in raw
    assert "event: done" in raw
    assert "onnx_fast_pass" in raw

    done_line = [ln for ln in raw.splitlines() if ln.startswith("data: ") and "onnx_fast_pass" in ln][-1]
    done_payload = json.loads(done_line[len("data: "):])
    aid = done_payload["analysis_id"]
    read_back = client.get(f"/api/yms/analyses/{aid}")
    assert read_back.status_code == 200
    assert read_back.json()["status"] == "fast_pass"
