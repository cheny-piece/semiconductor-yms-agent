from __future__ import annotations

import json
from pathlib import Path

import duckdb

from app.agent.verifier import build_deterministic_fallback_report
from app.analytics.commonality import _benjamini_hochberg, run_lot_commonality_analysis
from app.analytics.duckdb_store import YmsDuckDBStore
from scripts.eval_commonality import run_commonality_eval
from scripts.seed_yms_db import STEPS_CATALOG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _create_synthetic_lot_db(
    db_path: Path,
    *,
    lot_id: str,
    wafer_specs: list[tuple[int, float, bool]],
    routing_override: dict[tuple[int, str], tuple[str, str]] | None = None,
) -> YmsDuckDBStore:
    conn = duckdb.connect(str(db_path))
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
    overrides = routing_override or {}
    for slot, yld, is_abn in wafer_specs:
        wid = f"{lot_id}-W{slot:02d}"
        wafer_rows.append(
            (wid, lot_id, slot, "TEST_PROD", yld, 750, int(750 * (1 - yld / 100.0)), is_abn, "Edge-Ring" if is_abn else "none", False, "2026-12-24", "[]", "[]")
        )
        for step_seq, step_id, tools, recipe_id in STEPS_CATALOG:
            if (slot, step_id) in overrides:
                t_id, ch_id = overrides[(slot, step_id)]
            else:
                flat = [(t, c) for t, chs in tools for c in chs]
                t_id, ch_id = flat[(slot + step_seq) % len(flat)]
            routing_rows.append((lot_id, wid, step_seq, step_id, t_id, ch_id, recipe_id, "2026-12-24 08:00:00"))

    conn.executemany("INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", wafer_rows)
    conn.executemany("INSERT INTO lot_routing VALUES (?,?,?,?,?,?,?,?)", routing_rows)
    conn.close()
    return YmsDuckDBStore(db_path)


def test_benjamini_hochberg_monotonicity_and_ties() -> None:
    assert _benjamini_hochberg([]) == []
    assert _benjamini_hochberg([0.03]) == [0.03]

    # Tied p-values must receive identical adjusted q-values and remain monotonic
    q_vals = _benjamini_hochberg([0.02, 0.5, 0.02, 0.001])
    assert abs(q_vals[3] - 0.004) < 1e-9
    assert abs(q_vals[0] - q_vals[2]) < 1e-9
    assert abs(q_vals[0] - (4 / 3) * 0.02) < 1e-9
    assert abs(q_vals[1] - 0.5) < 1e-9


def test_fdr_suppresses_normal_lot_chance_false_positive(tmp_path) -> None:
    # 25 wafers, 2 random failures both happen to land on CVD-02/CH-A (raw Fisher p < 0.05, but across 16 chambers FDR q >> 0.05)
    # Use 6 wafers on CVD-02/CH-A (2 failed, 4 normal) and 19 normal elsewhere -> raw p = C(6,2)/C(25,2) = 15/300 = 0.05,
    # or 5 wafers on CVD-02/CH-A (2 failed, 3 normal) -> raw p = 10/300 = 0.0333 (< 0.05 raw!), BH FDR q = 16 * 0.0333 = 0.533 (> 0.05!)
    wafer_specs = [(s, 86.0 if s <= 2 else 98.0, s <= 2) for s in range(1, 26)]
    overrides: dict[tuple[int, str], tuple[str, str]] = {}
    for s in range(1, 26):
        if s <= 5:
            overrides[(s, "CVD_OXIDE")] = ("CVD-02", "CH-A")
        else:
            other = [("CVD-01", "CH-A"), ("CVD-01", "CH-B"), ("CVD-02", "CH-B")]
            overrides[(s, "CVD_OXIDE")] = other[s % 3]
        # Spread remaining steps evenly so no other chamber collects both failed wafers
        litho = [("SCAN-03", "STAGE-1"), ("SCAN-03", "STAGE-2"), ("SCAN-04", "STAGE-1"), ("SCAN-04", "STAGE-2")]
        etch = [("ETCH-02", "CH-A"), ("ETCH-02", "CH-B"), ("ETCH-03", "CH-A"), ("ETCH-03", "CH-B")]
        cmp_p = [("CMP-01", "PLATEN-1"), ("CMP-01", "PLATEN-2"), ("CMP-02", "PLATEN-1"), ("CMP-02", "PLATEN-2")]
        overrides[(s, "LITHO_DUV")] = litho[s % 4]
        overrides[(s, "ETCH_MAIN")] = etch[(s + 1) % 4]
        overrides[(s, "CMP_POLISH")] = cmp_p[(s + 2) % 4]

    store = _create_synthetic_lot_db(
        tmp_path / "fdr_fp.duckdb",
        lot_id="LOT-FDR-FP",
        wafer_specs=wafer_specs,
        routing_override=overrides,
    )
    res = run_lot_commonality_analysis(store, lot_id="LOT-FDR-FP", top_k=6)
    assert res["fdr_method"] == "benjamini_hochberg"
    assert res["composite_unmasked"] is False
    top1 = res["suspects"][0]
    assert top1["p_value"] < 0.05
    assert top1["p_value_fdr"] > 0.05
    assert all(s["is_significant"] is False for s in res["suspects"])


def test_composite_dual_chamber_unmasks_asymmetric_and_diluted_roots(tmp_path) -> None:
    # Disjoint dual-chamber lot with severe yield drop on ETCH-03/CH-B (slots 1..8, ~70%)
    # and moderate yield drop on CMP-01/PLATEN-2 (slots 9..16, ~89%).
    # Without composite unmasking, CMP-01/PLATEN-2 yield_delta_raw is diluted/positive due to slots 1..8!
    wafer_specs = []
    for s in range(1, 26):
        if s <= 8:
            wafer_specs.append((s, 70.0 if s <= 7 else 98.0, s <= 7))
        elif s <= 16:
            wafer_specs.append((s, 89.0 if s <= 15 else 98.0, s <= 15))
        else:
            wafer_specs.append((s, 98.0, False))

    overrides: dict[tuple[int, str], tuple[str, str]] = {}
    for s in range(1, 26):
        if s <= 8:
            overrides[(s, "ETCH_MAIN")] = ("ETCH-03", "CH-B")
        else:
            other_etch = [("ETCH-02", "CH-A"), ("ETCH-02", "CH-B"), ("ETCH-03", "CH-A")]
            overrides[(s, "ETCH_MAIN")] = other_etch[s % 3]

        if 9 <= s <= 16:
            overrides[(s, "CMP_POLISH")] = ("CMP-01", "PLATEN-2")
        else:
            other_cmp = [("CMP-01", "PLATEN-1"), ("CMP-02", "PLATEN-1"), ("CMP-02", "PLATEN-2")]
            overrides[(s, "CMP_POLISH")] = other_cmp[s % 3]

        litho = [("SCAN-03", "STAGE-1"), ("SCAN-03", "STAGE-2"), ("SCAN-04", "STAGE-1"), ("SCAN-04", "STAGE-2")]
        cvd = [("CVD-01", "CH-A"), ("CVD-01", "CH-B"), ("CVD-02", "CH-A"), ("CVD-02", "CH-B")]
        overrides[(s, "LITHO_DUV")] = litho[s % 4]
        overrides[(s, "CVD_OXIDE")] = cvd[(s + 1) % 4]

    store = _create_synthetic_lot_db(
        tmp_path / "composite_diluted.duckdb",
        lot_id="LOT-COMP-DILUTED",
        wafer_specs=wafer_specs,
        routing_override=overrides,
    )
    res = run_lot_commonality_analysis(store, lot_id="LOT-COMP-DILUTED", top_k=6)
    assert res["composite_unmasked"] is True
    by_key = {(s["step_id"], s["tool_id"], s["chamber_id"]): s for s in res["suspects"][:3]}

    etch_s = by_key[("ETCH_MAIN", "ETCH-03", "CH-B")]
    cmp_s = by_key[("CMP_POLISH", "CMP-01", "PLATEN-2")]

    # Raw yield delta on moderate CMP-01/PLATEN-2 was diluted (>= 0%), but clean delta is strongly negative!
    assert cmp_s["yield_delta_raw_pct"] >= -1.0
    assert cmp_s["yield_delta_pct"] < -6.0
    assert cmp_s["composite_adjusted"] is True
    assert cmp_s["is_significant"] is True

    assert etch_s["yield_delta_pct"] < -15.0
    assert etch_s["composite_adjusted"] is True
    assert etch_s["is_significant"] is True

    # No internal private sort keys leaked
    for s in res["suspects"]:
        assert not any(k.startswith("_") for k in s)
        assert "p_value_fdr" in s
        assert "evidence_id" in s


def test_commonality_empty_zero_abnormal_and_cooccurring_lot(tmp_path) -> None:
    empty_store = _create_synthetic_lot_db(
        tmp_path / "empty.duckdb",
        lot_id="LOT-ONLY",
        wafer_specs=[(1, 98.0, False)],
    )
    missing = run_lot_commonality_analysis(empty_store, lot_id="LOT-NONE", top_k=0)
    assert missing["total_wafers"] == 0
    assert missing["suspects"] == []
    assert missing["fdr_method"] == "benjamini_hochberg"

    # Real seeded DuckDB: co-occurring composite LOT-202612-05 and normal LOT-202612-06
    ddb = YmsDuckDBStore.from_settings()
    comp_res = run_lot_commonality_analysis(ddb, lot_id="LOT-202612-05", top_k=6)
    comp_keys = {(s["step_id"], s["tool_id"], s["chamber_id"]): s for s in comp_res["suspects"][:3]}
    assert ("ETCH_MAIN", "ETCH-03", "CH-B") in comp_keys
    assert ("CMP_POLISH", "CMP-01", "PLATEN-2") in comp_keys
    assert comp_keys[("ETCH_MAIN", "ETCH-03", "CH-B")]["is_significant"] is True
    assert comp_keys[("CMP_POLISH", "CMP-01", "PLATEN-2")]["is_significant"] is True

    norm_res = run_lot_commonality_analysis(ddb, lot_id="LOT-202612-06", top_k=6)
    assert all(s["is_significant"] is False for s in norm_res["suspects"])


def test_eval_commonality_and_contract_with_verifier_and_frontend(tmp_path) -> None:
    eval_out = tmp_path / "eval_commonality.json"
    report = run_commonality_eval(output_path=eval_out)
    assert eval_out.exists()
    parsed = json.loads(eval_out.read_text(encoding="utf-8"))
    assert parsed["top1_hit_rate"] == 1.0
    assert parsed["top3_hit_rate"] == 1.0
    assert parsed["normal_lot_false_positive_rate"] == 0.0
    assert parsed["composite_both_roots_top3_rate"] == 1.0
    assert parsed["composite_undiluted_delta_rate"] == 1.0
    assert report["fdr_method"] == "benjamini_hochberg"

    # Verifier deterministic fallback rationale includes FDR q when available
    ddb = YmsDuckDBStore.from_settings()
    comm = run_lot_commonality_analysis(ddb, lot_id="LOT-202612-01", top_k=6)
    fallback = build_deterministic_fallback_report(
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        final_pattern="Edge-Ring",
        is_composite=False,
        yield_pct=82.0,
        commonality=comm,
        kb_docs=[],
        vlm_result=None,
        fallback_reason="test",
    )
    assert "FDR q=" in fallback["root_cause_hypotheses"][0]["rationale"]

    # Frontend App.jsx displays composite-adjusted badge & FDR tooltip
    app_jsx = (PROJECT_ROOT / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8")
    assert "p_value_fdr" in app_jsx
    assert "composite_adjusted" in app_jsx
    assert "yield_delta_raw_pct" in app_jsx
