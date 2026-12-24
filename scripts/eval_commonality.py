from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from app.analytics.commonality import run_lot_commonality_analysis
from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import BASE_DIR
from scripts.seed_yms_db import STEPS_CATALOG


def run_commonality_eval(
    n_abnormal_lots: int = 20,
    n_normal_lots: int = 10,
    n_composite_lots: int = 10,
    seed: int = 2027,
    output_path: Path | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "eval_commonality.duckdb"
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

        # Build 20 abnormal ground-truth lots (varying signal strength 0.75..0.95) + 10 normal control lots
        all_chambers = [
            (step_id, tool_id, ch)
            for _, step_id, tools, _ in STEPS_CATALOG
            for tool_id, chs in tools
            for ch in chs
        ]

        ground_truth: dict[str, tuple[str, str, str] | None] = {}
        composite_truth: dict[str, tuple[tuple[str, str, str], tuple[str, str, str]]] = {}
        wafer_rows = []
        routing_rows = []

        for idx in range(n_abnormal_lots + n_normal_lots):
            is_abn_lot = idx < n_abnormal_lots
            lot_id = f"EVAL-LOT-{idx + 1:02d}"
            root = all_chambers[idx % len(all_chambers)] if is_abn_lot else None
            ground_truth[lot_id] = root
            fail_prob = float(rng.uniform(0.75, 0.95)) if is_abn_lot else 0.0

            for slot in range(1, 26):
                wid = f"{lot_id}-W{slot:02d}"
                hit_root = False
                for step_seq, step_id, tools, recipe_id in STEPS_CATALOG:
                    if root and step_id == root[0] and slot <= 10:
                        t_id, ch_id = root[1], root[2]
                        hit_root = True
                    else:
                        cands = [
                            (t, c)
                            for t, chs in tools
                            for c in chs
                            if (not root) or (step_id != root[0]) or ((t, c) != (root[1], root[2]))
                        ]
                        t_id, ch_id = cands[int(rng.integers(0, len(cands)))]
                    routing_rows.append((lot_id, wid, step_seq, step_id, t_id, ch_id, recipe_id, "2026-12-22 10:00:00"))

                if is_abn_lot and hit_root and rng.random() < fail_prob:
                    is_abn = True
                    yld = round(float(rng.uniform(74.0, 89.0)), 2)
                elif rng.random() < 0.04:
                    is_abn = True
                    yld = round(float(rng.uniform(86.0, 92.0)), 2)
                else:
                    is_abn = False
                    yld = round(float(rng.uniform(96.5, 99.2)), 2)

                wafer_rows.append(
                    (wid, lot_id, slot, "EVAL_PROD", yld, 750, int(750 * (1 - yld / 100.0)), is_abn, "Edge-Ring" if is_abn else "none", False, "2026-12-22", "[]", "[]")
                )

        # Build composite dual-chamber lots with disjoint/asymmetric severity roots
        step_buckets = [
            [(step_id, tool_id, ch) for tool_id, chs in tools for ch in chs]
            for _, step_id, tools, _ in STEPS_CATALOG
        ]
        for c_idx in range(n_composite_lots):
            lot_id = f"EVAL-COMP-{c_idx + 1:02d}"
            step_a = step_buckets[c_idx % len(step_buckets)]
            step_b = step_buckets[(c_idx + 1) % len(step_buckets)]
            root_a = step_a[c_idx % len(step_a)]
            root_b = step_b[(c_idx + 1) % len(step_b)]
            composite_truth[lot_id] = (root_a, root_b)

            fail_prob_a = float(rng.uniform(0.85, 0.95))
            fail_prob_b = float(rng.uniform(0.85, 0.95))
            for slot in range(1, 31):
                wid = f"{lot_id}-W{slot:02d}"
                hit_a = slot <= 10
                hit_b = 11 <= slot <= 20
                for step_seq, step_id, tools, recipe_id in STEPS_CATALOG:
                    if step_id == root_a[0] and hit_a:
                        t_id, ch_id = root_a[1], root_a[2]
                    elif step_id == root_b[0] and hit_b:
                        t_id, ch_id = root_b[1], root_b[2]
                    else:
                        cands = [
                            (t, c)
                            for t, chs in tools
                            for c in chs
                            if (step_id != root_a[0] or (t, c) != (root_a[1], root_a[2]))
                            and (step_id != root_b[0] or (t, c) != (root_b[1], root_b[2]))
                        ]
                        t_id, ch_id = cands[int(rng.integers(0, len(cands)))]
                    routing_rows.append((lot_id, wid, step_seq, step_id, t_id, ch_id, recipe_id, "2026-12-22 10:00:00"))

                if hit_a and rng.random() < fail_prob_a:
                    is_abn = True
                    yld = round(float(rng.uniform(68.0, 77.0)), 2)
                elif hit_b and rng.random() < fail_prob_b:
                    is_abn = True
                    yld = round(float(rng.uniform(84.0, 90.0)), 2)
                else:
                    is_abn = False
                    yld = round(float(rng.uniform(96.8, 99.3)), 2)

                wafer_rows.append(
                    (wid, lot_id, slot, "EVAL_PROD", yld, 750, int(750 * (1 - yld / 100.0)), is_abn, "Edge-Ring+Scratch" if is_abn else "none", hit_a or hit_b, "2026-12-22", "[]", "[]")
                )

        conn.executemany("INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", wafer_rows)
        conn.executemany("INSERT INTO lot_routing VALUES (?,?,?,?,?,?,?,?)", routing_rows)
        conn.close()

        store = YmsDuckDBStore(db_path)
        top1_hits = 0
        top3_hits = 0
        normal_false_positives = 0
        composite_both_hits = 0
        composite_undiluted = 0
        latencies_ms: list[float] = []

        for lot_id, gt in ground_truth.items():
            t0 = time.perf_counter()
            res = run_lot_commonality_analysis(store, lot_id=lot_id, top_k=6)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            suspects = res["suspects"]
            if gt is not None:
                top_keys = [(s["step_id"], s["tool_id"], s["chamber_id"]) for s in suspects]
                if top_keys and top_keys[0] == gt:
                    top1_hits += 1
                if gt in top_keys[:3]:
                    top3_hits += 1
            else:
                if any(s["is_significant"] for s in suspects):
                    normal_false_positives += 1

        for lot_id, (root_a, root_b) in composite_truth.items():
            t0 = time.perf_counter()
            res = run_lot_commonality_analysis(store, lot_id=lot_id, top_k=6)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            suspects = res["suspects"]
            by_key = {(s["step_id"], s["tool_id"], s["chamber_id"]): s for s in suspects[:3]}
            sa, sb = by_key.get(root_a), by_key.get(root_b)
            if sa and sb and sa.get("is_significant") and sb.get("is_significant"):
                composite_both_hits += 1
            if sa and sb and sa["yield_delta_pct"] < -2.0 and sb["yield_delta_pct"] < -2.0:
                composite_undiluted += 1

    report = {
        "eval_name": "L2_commonality_analysis",
        "fdr_method": "benjamini_hochberg",
        "abnormal_lots": n_abnormal_lots,
        "normal_control_lots": n_normal_lots,
        "composite_dual_lots": n_composite_lots,
        "top1_hit_rate": round(top1_hits / n_abnormal_lots, 4),
        "top3_hit_rate": round(top3_hits / n_abnormal_lots, 4),
        "normal_lot_false_positive_rate": round(normal_false_positives / n_normal_lots, 4),
        "composite_both_roots_top3_rate": round(composite_both_hits / n_composite_lots, 4) if n_composite_lots else 1.0,
        "composite_undiluted_delta_rate": round(composite_undiluted / n_composite_lots, 4) if n_composite_lots else 1.0,
        "p50_latency_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
    }
    out_path = output_path or (BASE_DIR / "reports" / "eval_commonality.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(run_commonality_eval(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
