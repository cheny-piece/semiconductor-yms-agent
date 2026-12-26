from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from app.config import BASE_DIR, _resolve_path
from app.vision.features import extract_wafer_features
from app.vision.synthetic import generate_synthetic_wafer


STEPS_CATALOG: list[tuple[int, str, list[tuple[str, list[str]]], str]] = [
    (10, "LITHO_DUV", [("SCAN-03", ["STAGE-1", "STAGE-2"]), ("SCAN-04", ["STAGE-1", "STAGE-2"])], "RCP_LITHO_M4"),
    (20, "ETCH_MAIN", [("ETCH-02", ["CH-A", "CH-B"]), ("ETCH-03", ["CH-A", "CH-B"])], "RCP_ETCH_SI"),
    (30, "CVD_OXIDE", [("CVD-01", ["CH-A", "CH-B"]), ("CVD-02", ["CH-A", "CH-B"])], "RCP_CVD_ILD"),
    (40, "CMP_POLISH", [("CMP-01", ["PLATEN-1", "PLATEN-2"]), ("CMP-02", ["PLATEN-1", "PLATEN-2"])], "RCP_CMP_CU"),
]

LOT_SCENARIOS: list[dict[str, Any]] = [
    {
        "lot_id": "LOT-202612-01",
        "product_code": "N7_LOGIC_A",
        "date": "2026-12-18",
        "pattern": "Edge-Ring",
        "secondary": None,
        "root_causes": [("ETCH_MAIN", "ETCH-03", "CH-B")],
        "fail_prob_on_root": 0.92,
        "desc": "刻蚀机 ETCH-03 CH-B 边缘聚焦环磨损导致 Edge-Ring 良率暴跌",
    },
    {
        "lot_id": "LOT-202612-02",
        "product_code": "N7_LOGIC_A",
        "date": "2026-12-19",
        "pattern": "Center",
        "secondary": None,
        "root_causes": [("CVD_OXIDE", "CVD-02", "CH-A")],
        "fail_prob_on_root": 0.90,
        "desc": "CVD-02 CH-A 中心喷淋头气流偏移导致 Center 缺陷",
    },
    {
        "lot_id": "LOT-202612-03",
        "product_code": "N5_SOC_B",
        "date": "2026-12-20",
        "pattern": "Scratch",
        "secondary": None,
        "root_causes": [("CMP_POLISH", "CMP-01", "PLATEN-2")],
        "fail_prob_on_root": 0.88,
        "desc": "CMP-01 PLATEN-2 研磨垫颗粒残留引起晶圆划伤（Scratch）",
    },
    {
        "lot_id": "LOT-202612-04",
        "product_code": "N5_SOC_B",
        "date": "2026-12-20",
        "pattern": "Donut",
        "secondary": None,
        "root_causes": [("LITHO_DUV", "SCAN-04", "STAGE-1")],
        "fail_prob_on_root": 0.90,
        "desc": "SCAN-04 STAGE-1 晶圆卡盘真空异常引起中环焦深漂移（Donut）",
    },
    {
        "lot_id": "LOT-202612-05",
        "product_code": "N7_LOGIC_A",
        "date": "2026-12-21",
        "pattern": "Edge-Ring",
        "secondary": "Scratch",
        "root_causes": [("ETCH_MAIN", "ETCH-03", "CH-B"), ("CMP_POLISH", "CMP-01", "PLATEN-2")],
        "fail_prob_on_root": 0.95,
        "desc": "复合缺陷案例（Edge-Ring + Scratch 叠加，触发 VLM 视觉复核）",
    },
    {
        "lot_id": "LOT-202612-06",
        "product_code": "N7_LOGIC_A",
        "date": "2026-12-22",
        "pattern": "none",
        "secondary": None,
        "root_causes": [],
        "fail_prob_on_root": 0.0,
        "desc": "正常对照批次（触发 0-Token 确定性快路径）",
    },
]


def _load_real_wm811k_pools(wm811k_pkl: Path) -> dict[str, list[np.ndarray]]:
    """Load real WM-811K wafer map pools per defect class if available locally."""
    if not wm811k_pkl.exists():
        return {}
    try:
        import pandas as pd

        df = pd.read_pickle(wm811k_pkl)
        pools: dict[str, list[np.ndarray]] = {}
        for _, row in df.iterrows():
            cls = str(row["failureType"]).strip()
            arr = np.asarray(row["waferMap"], dtype=np.uint8)
            valid = int((arr > 0).sum())
            if arr.ndim == 2 and 24 <= arr.shape[0] <= 56 and 24 <= arr.shape[1] <= 56 and valid >= 250:
                fail_rate = float((arr == 2).sum()) / valid
                # For normal reference wafers ("none"), pick genuinely high-yield real WM-811K wafers (>=96.8%)
                if cls == "none" and fail_rate > 0.032:
                    continue
                bucket = pools.setdefault(cls, [])
                if len(bucket) < 40:
                    bucket.append(arr)
        return pools
    except Exception:
        return {}


def _overlay_scratch_on_real_wafer(base_wm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Superimpose a realistic diagonal scratch onto a real WM-811K Edge-Ring wafer for composite VLM demo."""
    wm = base_wm.copy()
    h, w = wm.shape
    ys, xs = np.indices((h, w))
    ny = (ys - (h - 1) / 2.0) / max((h - 1) / 2.0, 1.0)
    nx = (xs - (w - 1) / 2.0) / max((w - 1) / 2.0, 1.0)
    disk = wm > 0
    ang = rng.uniform(0.3, 1.2)
    proj = nx * np.cos(ang) + ny * np.sin(ang)
    along = -nx * np.sin(ang) + ny * np.cos(ang)
    mask = disk & (np.abs(proj - 0.05) <= 0.075) & (along >= -0.75) & (along <= 0.75)
    wm[mask] = 2
    return wm


def seed_database(db_path: Path, seed: int = 2026) -> dict[str, Any]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    wal_path = db_path.with_name(db_path.name + ".wal")
    if wal_path.exists():
        wal_path.unlink()

    rng = np.random.default_rng(seed)
    real_pools = _load_real_wm811k_pools(BASE_DIR / "data" / "raw" / "wm811k" / "test.pkl")
    real_wafer_count = 0
    conn = duckdb.connect(str(db_path))

    conn.execute(
        """
        CREATE TABLE wafers (
            wafer_id VARCHAR PRIMARY KEY,
            lot_id VARCHAR,
            slot_no INTEGER,
            product_code VARCHAR,
            yield_pct DOUBLE,
            total_dies INTEGER,
            fail_dies INTEGER,
            is_abnormal BOOLEAN,
            true_pattern VARCHAR,
            is_composite BOOLEAN,
            created_date VARCHAR,
            wafer_map_json VARCHAR,
            feature_vec_json VARCHAR
        );
        CREATE TABLE lot_routing (
            lot_id VARCHAR,
            wafer_id VARCHAR,
            step_seq INTEGER,
            step_id VARCHAR,
            tool_id VARCHAR,
            chamber_id VARCHAR,
            recipe_id VARCHAR,
            process_time VARCHAR
        );
        CREATE TABLE tool_history (
            stat_date VARCHAR,
            step_id VARCHAR,
            tool_id VARCHAR,
            chamber_id VARCHAR,
            processed_wafers INTEGER,
            avg_yield_pct DOUBLE,
            rf_hours_since_pm DOUBLE,
            pm_event VARCHAR
        );
        CREATE TABLE wat_metrics (
            wafer_id VARCHAR PRIMARY KEY,
            lot_id VARCHAR,
            vt_nmos_mv DOUBLE,
            contact_res_ohm DOUBLE,
            gate_ox_bdv_v DOUBLE,
            edge_cd_nm DOUBLE
        );
        """
    )

    wafer_rows: list[tuple[Any, ...]] = []
    routing_rows: list[tuple[Any, ...]] = []
    wat_rows: list[tuple[Any, ...]] = []

    for sc in LOT_SCENARIOS:
        lot_id = sc["lot_id"]
        root_map = {step: (tool, ch) for step, tool, ch in sc["root_causes"]}

        for slot in range(1, 26):
            wafer_id = f"{lot_id}-W{slot:02d}"
            wafer_steps: dict[str, tuple[str, str]] = {}

            for step_seq, step_id, tools, recipe_id in STEPS_CATALOG:
                # Assign roughly 40% of wafers to root-cause chamber when applicable
                if step_id in root_map and slot <= 11:
                    tool_id, chamber_id = root_map[step_id]
                else:
                    # Pick among remaining tool/chamber pairs
                    candidates = [
                        (t, c)
                        for t, chs in tools
                        for c in chs
                        if (step_id not in root_map) or ((t, c) != root_map[step_id])
                    ]
                    t_idx = int(rng.integers(0, len(candidates)))
                    tool_id, chamber_id = candidates[t_idx]
                wafer_steps[step_id] = (tool_id, chamber_id)
                routing_rows.append(
                    (
                        lot_id,
                        wafer_id,
                        step_seq,
                        step_id,
                        tool_id,
                        chamber_id,
                        recipe_id,
                        f"{sc['date']} {8 + step_seq // 10:02d}:{slot:02d}:00",
                    )
                )

            hit_roots = sum(
                1 for step_id, pair in root_map.items() if wafer_steps.get(step_id) == pair
            )
            is_composite = False
            if sc["pattern"] == "none":
                pat = "none"
                sec = None
            elif hit_roots > 0 and rng.random() < sc["fail_prob_on_root"]:
                pat = sc["pattern"]
                sec = sc["secondary"] if (sc["secondary"] and hit_roots >= 2) else None
                is_composite = sec is not None
            else:
                # Rare background random anomaly (4%) so stats are realistic
                if rng.random() < 0.04:
                    pat = "Random"
                    sec = None
                else:
                    pat = "none"
                    sec = None

            if pat in real_pools and real_pools[pat]:
                pool = real_pools[pat]
                wm = pool[int(rng.integers(0, len(pool)))].copy()
                if sec == "Scratch":
                    wm = _overlay_scratch_on_real_wafer(wm, rng)
                real_wafer_count += 1
            else:
                wm = generate_synthetic_wafer(pat, rng=rng, size=32, secondary_pattern=sec)
            vec, summary = extract_wafer_features(wm)
            yield_pct = float(summary["yield_pct"])
            is_abnormal = bool(pat != "none" or yield_pct < 93.0)

            wafer_rows.append(
                (
                    wafer_id,
                    lot_id,
                    slot,
                    sc["product_code"],
                    yield_pct,
                    int(summary["total_valid_dies"]),
                    int(summary["total_fail_dies"]),
                    is_abnormal,
                    pat if not is_composite else f"{pat}+{sec}",
                    is_composite,
                    sc["date"],
                    json.dumps(wm.tolist()),
                    json.dumps([round(float(x), 5) for x in vec.tolist()]),
                )
            )

            # WAT electrical metrics correlated with physical defect
            vt = 310.0 + float(rng.normal(0, 4.0)) + (18.0 if pat == "Center" else 0.0)
            rc = 12.5 + float(rng.normal(0, 0.8)) + (6.5 if pat == "Edge-Ring" else 0.0)
            bdv = 8.4 + float(rng.normal(0, 0.15)) - (0.9 if pat == "Donut" else 0.0)
            cd = 28.0 + float(rng.normal(0, 0.5)) + (4.2 if pat == "Edge-Ring" else 0.0)
            wat_rows.append(
                (wafer_id, lot_id, round(vt, 2), round(rc, 2), round(bdv, 2), round(cd, 2))
            )

    conn.executemany("INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", wafer_rows)
    conn.executemany("INSERT INTO lot_routing VALUES (?,?,?,?,?,?,?,?)", routing_rows)
    conn.executemany("INSERT INTO wat_metrics VALUES (?,?,?,?,?,?)", wat_rows)

    # 20-day tool history with PM degradation on root-cause chambers
    base_day = date(2026, 12, 22)
    bad_chambers = {
        ("ETCH_MAIN", "ETCH-03", "CH-B"): ("Focus Ring Wear (420h RF)", 83.5, 420.0),
        ("CVD_OXIDE", "CVD-02", "CH-A"): ("Showerhead Flow Drift", 86.0, 360.0),
        ("CMP_POLISH", "CMP-01", "PLATEN-2"): ("Pad Conditioning Overdue", 88.2, 290.0),
        ("LITHO_DUV", "SCAN-04", "STAGE-1"): ("Chuck Vacuum Drift", 87.1, 310.0),
    }
    history_rows: list[tuple[Any, ...]] = []
    for days_ago in range(19, -1, -1):
        d_str = (base_day - timedelta(days=days_ago)).isoformat()
        for _, step_id, tools, _ in STEPS_CATALOG:
            for tool_id, chs in tools:
                for ch in chs:
                    key = (step_id, tool_id, ch)
                    if key in bad_chambers and days_ago <= 5:
                        note, target_y, max_rf = bad_chambers[key]
                        drift = (5 - days_ago) / 5.0
                        yld = round(97.5 - drift * (97.5 - target_y) + float(rng.normal(0, 0.4)), 2)
                        rf_h = round(max_rf - days_ago * 18.0, 1)
                        pm_ev = note if days_ago == 0 else ""
                    else:
                        yld = round(97.6 + float(rng.normal(0, 0.5)), 2)
                        rf_h = round(60.0 + (19 - days_ago) * 6.0, 1)
                        pm_ev = "Routine PM Completed" if days_ago == 10 else ""
                    history_rows.append(
                        (d_str, step_id, tool_id, ch, int(rng.integers(18, 35)), yld, rf_h, pm_ev)
                    )
    conn.executemany("INSERT INTO tool_history VALUES (?,?,?,?,?,?,?,?)", history_rows)

    # Read-only allowlisted views for Agent SQL sandbox
    conn.execute(
        """
        CREATE VIEW v_wafer_summary AS
        SELECT wafer_id, lot_id, slot_no, product_code, yield_pct, total_dies, fail_dies,
               is_abnormal, true_pattern, is_composite, created_date
        FROM wafers;

        CREATE VIEW v_lot_routing AS
        SELECT lot_id, wafer_id, step_seq, step_id, tool_id, chamber_id, recipe_id, process_time
        FROM lot_routing;

        CREATE VIEW v_tool_history AS
        SELECT stat_date, step_id, tool_id, chamber_id, processed_wafers,
               avg_yield_pct, rf_hours_since_pm, pm_event
        FROM tool_history;

        CREATE VIEW v_wat_metrics AS
        SELECT wafer_id, lot_id, vt_nmos_mv, contact_res_ohm, gate_ox_bdv_v, edge_cd_nm
        FROM wat_metrics;
        """
    )
    conn.close()

    return {
        "db_path": str(db_path),
        "lots": len(LOT_SCENARIOS),
        "wafers": len(wafer_rows),
        "real_wm811k_wafers": real_wafer_count,
        "routing_rows": len(routing_rows),
        "tool_history_rows": len(history_rows),
        "wat_rows": len(wat_rows),
    }


def resolve_seed_db_path(raw_path: str | None = None) -> Path:
    """Resolve target DuckDB path, honoring explicit override or DUCKDB_PATH env var."""
    candidate = raw_path if (raw_path is not None and raw_path.strip()) else os.getenv("DUCKDB_PATH")
    return _resolve_path(candidate, "data/yms_analytics.duckdb")


def main(db_path: Path | None = None) -> dict[str, Any]:
    target = db_path if db_path is not None else resolve_seed_db_path()
    stats = seed_database(target)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


if __name__ == "__main__":
    main()
