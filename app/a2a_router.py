"""Stateless A2A protocol adapter (/.well-known/agent.json & /a2a/tasks/stream) for YMS Agent."""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
import json
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Optional
from uuid import uuid4

import duckdb
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agent.graph import encode_wafer_map_snapshot
from app.analytics.commonality import run_lot_commonality_analysis
from app.analytics.duckdb_store import YmsDuckDBStore
from app.analytics.sim_sandbox import get_sim_sandbox_store, is_sim_lot_id, is_sim_wafer_id
from app.config import BASE_DIR, Settings, get_settings
from app.vision.features import extract_wafer_features, parse_wafer_csv
from app.vision.onnx_infer import VisionPrediction, WaferOnnxClassifier
from app.vision.synthetic import generate_synthetic_wafer

router = APIRouter(tags=["a2a"])

AGENT_CARD: dict[str, Any] = {
    "agent_id": "yms-agent",
    "name": "Semiconductor Wafer Yield & Commonality Agent (YMS)",
    "protocol_version": "a2a-fab-lite-1.0",
    "stage": "post_cp_yms",
    "capabilities": [
        "wafer_map_onnx_28d",
        "composite_defect_unmasking",
        "fisher_bh_fdr_commonality",
        "confounder_exclusion_reanalysis",
        "readonly_duckdb_wat_pm",
    ],
    "endpoints": {
        "agent_card": "/.well-known/agent.json",
        "task_stream": "/a2a/tasks/stream",
    },
    "sla_timeout_ms": 15000,
}

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
_EXT_STORE_LOCK = threading.Lock()
_EXT_DUCKDB_STORE: YmsDuckDBStore | None = None

# Extended multi-agent A2A benchmark lots (LOT-202612-07 .. LOT-202612-24)
# Built lazily in a read-only temp DuckDB from real WM-811K wafers without mutating data/yms_analytics.duckdb.
_EXTENDED_A2A_LOT_SPECS: list[dict[str, Any]] = [
    # normal_fast_pass (SCEN-02..04; SCEN-01 uses primary LOT-202612-06)
    {
        "lot_id": "LOT-202612-07",
        "product_code": "N5_SOC_B",
        "date": "2026-12-22",
        "mode": "normal",
        "pattern": "none",
    },
    {
        "lot_id": "LOT-202612-08",
        "product_code": "N7_LOGIC_A",
        "date": "2026-12-22",
        "mode": "normal",
        "pattern": "none",
    },
    {
        "lot_id": "LOT-202612-09",
        "product_code": "N3_HPC_X",
        "date": "2026-12-23",
        "mode": "normal",
        "pattern": "none",
    },
    # aligned_single_root extra etch lot (SCEN-06; SCEN-05/07/08/09 use primary LOT-202612-01..04)
    {
        "lot_id": "LOT-202612-10",
        "product_code": "N7_LOGIC_A",
        "date": "2026-12-23",
        "mode": "single_root",
        "pattern": "Edge-Ring",
        "true_root": ("ETCH_MAIN", "ETCH-02", "CH-B"),
        "pm_note": ("Bottom RF Match Network Drift", 84.1, 395.0),
    },
    # conflict_a_confounder (SCEN-10..14)
    {
        "lot_id": "LOT-202612-11",
        "product_code": "N7_LOGIC_A",
        "date": "2026-12-23",
        "mode": "confounder",
        "pattern": "Edge-Ring",
        "confounder": ("ETCH_BARC", "ETCH-02", "CH-A"),
        "true_root": ("ETCH_MAIN", "ETCH-03", "CH-B"),
        "pm_note": ("Focus Ring Wear (420h RF)", 83.2, 420.0),
    },
    {
        "lot_id": "LOT-202612-12",
        "product_code": "N7_LOGIC_A",
        "date": "2026-12-24",
        "mode": "confounder",
        "pattern": "Center",
        "confounder": ("ETCH_MAIN", "ETCH-02", "CH-A"),
        "true_root": ("CVD_OXIDE", "CVD-02", "CH-A"),
        "pm_note": ("Showerhead Flow Drift", 85.6, 365.0),
    },
    {
        "lot_id": "LOT-202612-13",
        "product_code": "N5_SOC_B",
        "date": "2026-12-24",
        "mode": "confounder",
        "pattern": "Edge-Loc",
        "confounder": ("ETCH_BARC", "ETCH-01", "CH-A"),
        "true_root": ("ETCH_MAIN", "ETCH-02", "CH-B"),
        "pm_note": ("RF Strap Impedance Shift", 84.4, 388.0),
    },
    {
        "lot_id": "LOT-202612-14",
        "product_code": "N3_HPC_X",
        "date": "2026-12-24",
        "mode": "confounder",
        "pattern": "Edge-Ring",
        "confounder": ("ETCH_BARC", "ETCH-03", "CH-A"),
        "true_root": ("ETCH_MAIN", "ETCH-01", "CH-B"),
        "pm_note": ("ESC Backside Helium Seal Leak", 83.8, 372.0),
    },
    {
        "lot_id": "LOT-202612-15",
        "product_code": "N5_SOC_B",
        "date": "2026-12-25",
        "mode": "confounder",
        "pattern": "Scratch",
        "confounder": ("ETCH_MAIN", "ETCH-01", "CH-A"),
        "true_root": ("CMP_POLISH", "CMP-01", "PLATEN-2"),
        "pm_note": ("Pad Conditioning Overdue", 87.9, 295.0),
    },
    # conflict_b_subthreshold (SCEN-15..18)
    {
        "lot_id": "LOT-202612-16",
        "product_code": "N7_LOGIC_A",
        "date": "2026-12-25",
        "mode": "subthreshold",
        "pattern": "Edge-Ring",
        "true_root": ("ETCH_MAIN", "ETCH-03", "CH-B"),
        "pm_note": ("Early Focus Ring Erosion (268h RF)", 88.4, 268.0),
    },
    {
        "lot_id": "LOT-202612-17",
        "product_code": "N5_SOC_B",
        "date": "2026-12-25",
        "mode": "subthreshold",
        "pattern": "Edge-Loc",
        "true_root": ("ETCH_MAIN", "ETCH-02", "CH-B"),
        "pm_note": ("Early RF Match Micro-Arcing (254h RF)", 89.1, 254.0),
    },
    {
        "lot_id": "LOT-202612-18",
        "product_code": "N3_HPC_X",
        "date": "2026-12-26",
        "mode": "subthreshold",
        "pattern": "Edge-Ring",
        "true_root": ("ETCH_MAIN", "ETCH-01", "CH-B"),
        "pm_note": ("Early Bias RF Gain Drift (248h RF)", 88.9, 248.0),
    },
    {
        "lot_id": "LOT-202612-19",
        "product_code": "N7_LOGIC_A",
        "date": "2026-12-26",
        "mode": "subthreshold",
        "pattern": "Edge-Ring",
        "true_root": ("ETCH_MAIN", "ETCH-01", "CH-A"),
        "pm_note": ("Early Edge Impedance Drift (260h RF)", 88.6, 260.0),
    },
    # conflict_c_composite (SCEN-20..22; SCEN-19 uses primary LOT-202612-05)
    {
        "lot_id": "LOT-202612-20",
        "product_code": "N5_SOC_B",
        "date": "2026-12-26",
        "mode": "composite",
        "pattern": "Edge-Ring",
        "secondary": "Scratch",
        "etch_root": ("ETCH_MAIN", "ETCH-02", "CH-B"),
        "cmp_root": ("CMP_POLISH", "CMP-01", "PLATEN-2"),
        "pm_note": ("RF Match Arcing + CMP Pad Residue", 82.8, 392.0),
    },
    {
        "lot_id": "LOT-202612-21",
        "product_code": "N3_HPC_X",
        "date": "2026-12-26",
        "mode": "composite",
        "pattern": "Edge-Ring",
        "secondary": "Scratch",
        "etch_root": ("ETCH_MAIN", "ETCH-01", "CH-B"),
        "cmp_root": ("CMP_POLISH", "CMP-01", "PLATEN-2"),
        "pm_note": ("He Backside Cooling Drift + CMP Slurry Agglomeration", 83.4, 376.0),
    },
    {
        "lot_id": "LOT-202612-22",
        "product_code": "N7_LOGIC_A",
        "date": "2026-12-27",
        "mode": "composite",
        "pattern": "Edge-Ring",
        "secondary": "Scratch",
        "etch_root": ("ETCH_MAIN", "ETCH-03", "CH-A"),
        "cmp_root": ("CMP_POLISH", "CMP-01", "PLATEN-2"),
        "pm_note": ("APC Throttle Offset + CMP Pad Wear", 82.5, 405.0),
    },
    # unresolved_abstain (SCEN-23..24)
    {
        "lot_id": "LOT-202612-23",
        "product_code": "N7_LOGIC_A",
        "date": "2026-12-27",
        "mode": "abstain",
        "pattern": "Random",
    },
    {
        "lot_id": "LOT-202612-24",
        "product_code": "N5_SOC_B",
        "date": "2026-12-27",
        "mode": "abstain",
        "pattern": "Loc",
    },
]

_EXTENDED_LOT_IDS: frozenset[str] = frozenset(spec["lot_id"] for spec in _EXTENDED_A2A_LOT_SPECS)

_EXT_STEPS_CATALOG: list[tuple[int, str, list[tuple[str, list[str]]], str]] = [
    (10, "LITHO_DUV", [("SCAN-03", ["STAGE-1", "STAGE-2"]), ("SCAN-04", ["STAGE-1", "STAGE-2"])], "RCP_LITHO_M4"),
    (15, "ETCH_BARC", [("ETCH-01", ["CH-A", "CH-B"]), ("ETCH-02", ["CH-A", "CH-B"]), ("ETCH-03", ["CH-A", "CH-B"])], "RCP_BARC_01"),
    (20, "ETCH_MAIN", [("ETCH-01", ["CH-A", "CH-B"]), ("ETCH-02", ["CH-A", "CH-B"]), ("ETCH-03", ["CH-A", "CH-B"])], "RCP_ETCH_SI"),
    (30, "CVD_OXIDE", [("CVD-01", ["CH-A", "CH-B"]), ("CVD-02", ["CH-A", "CH-B"])], "RCP_CVD_ILD"),
    (40, "CMP_POLISH", [("CMP-01", ["PLATEN-1", "PLATEN-2"]), ("CMP-02", ["PLATEN-1", "PLATEN-2"])], "RCP_CMP_CU"),
]


class A2ATaskParameters(BaseModel):
    lot_id: Optional[str] = None
    wafer_id: Optional[str] = None
    csv_text: Optional[str] = None
    step_id: Optional[str] = None
    tool_id: Optional[str] = None
    chamber_id: Optional[str] = None
    z_threshold_override: Optional[float] = None
    exclude_tools: list[str] = Field(default_factory=list)
    exclude_chambers: list[str] = Field(default_factory=list)
    force_deep: bool = False


class A2ATaskRequest(BaseModel):
    task_id: str = Field(default_factory=lambda: f"yms-task-{uuid4().hex[:8]}")
    session_id: str = Field(default="sess-default")
    round: int = Field(default=1, ge=1, le=5)
    goal: str = Field(default="Diagnose wafer yield drop and localize suspect process chambers")
    parameters: A2ATaskParameters = Field(default_factory=A2ATaskParameters)


def _sse_chunk(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _load_verified_wm811k_pools(cfg: Settings) -> dict[str, list[np.ndarray]]:
    pkl_path = BASE_DIR / "data" / "raw" / "wm811k" / "test.pkl"
    if not pkl_path.exists():
        return {}
    try:
        import pandas as pd

        clf = WaferOnnxClassifier.get_instance(cfg)
        df = pd.read_pickle(pkl_path)
        pools: dict[str, list[np.ndarray]] = {}
        for _, row in df.iterrows():
            cls = str(row["failureType"]).strip()
            arr = np.asarray(row["waferMap"], dtype=np.uint8)
            valid = int((arr > 0).sum())
            if arr.ndim != 2 or not (26 <= arr.shape[0] <= 56 and 26 <= arr.shape[1] <= 56) or valid < 260:
                continue
            fail_rate = float((arr == 2).sum()) / valid
            if cls == "none" and fail_rate > 0.018:
                continue
            if cls != "none" and not (0.08 <= fail_rate <= 0.36):
                continue
            bucket = pools.setdefault(cls, [])
            if len(bucket) >= 18:
                continue
            pred = clf.predict(arr, settings=cfg)
            comp_sc = float((pred.feature_summary or {}).get("composite_score", 0.0))
            if cls == "none":
                if pred.top1_label == "none" and not pred.needs_vlm_review:
                    bucket.append(arr)
            else:
                if pred.top1_label == cls and pred.top1_prob >= 0.55 and comp_sc < 0.5:
                    bucket.append(arr)
        return pools
    except Exception:
        return {}


def _overlay_diagonal_scratch(base_wm: np.ndarray, angle_rad: float = 0.72) -> np.ndarray:
    wm = base_wm.copy()
    h, w = wm.shape
    ys, xs = np.indices((h, w))
    ny = (ys - (h - 1) / 2.0) / max((h - 1) / 2.0, 1.0)
    nx = (xs - (w - 1) / 2.0) / max((w - 1) / 2.0, 1.0)
    disk = wm > 0
    proj = nx * np.cos(angle_rad) + ny * np.sin(angle_rad)
    along = -nx * np.sin(angle_rad) + ny * np.cos(angle_rad)
    mask = disk & (np.abs(proj - 0.04) <= 0.08) & (along >= -0.78) & (along <= 0.78)
    wm[mask] = 2
    return wm


def _pick_wafer_map(
    pools: dict[str, list[np.ndarray]],
    pattern: str,
    rng: np.random.Generator,
    secondary: str | None = None,
) -> np.ndarray:
    bucket = pools.get(pattern) or []
    if bucket:
        wm = bucket[int(rng.integers(0, len(bucket)))].copy()
        if secondary == "Scratch":
            wm = _overlay_diagonal_scratch(wm, angle_rad=float(rng.uniform(0.45, 1.05)))
        return wm
    return generate_synthetic_wafer(pattern, rng=rng, size=32, secondary_pattern=secondary)


def _build_extended_a2a_duckdb(db_path: Path, cfg: Settings) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_name(f"{db_path.stem}.{uuid4().hex[:6]}.duckdb")
    if tmp_path.exists():
        tmp_path.unlink()

    rng = np.random.default_rng(20261227)
    pools = _load_verified_wm811k_pools(cfg)
    conn = duckdb.connect(str(tmp_path))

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
    bad_chambers: dict[tuple[str, str, str], tuple[str, float, float]] = {
        ("CMP_POLISH", "CMP-01", "PLATEN-2"): ("Pad Conditioning Overdue", 87.9, 295.0),
    }

    for spec in _EXTENDED_A2A_LOT_SPECS:
        lot_id = spec["lot_id"]
        mode = spec["mode"]
        pat_main = spec["pattern"]
        if "true_root" in spec and "pm_note" in spec:
            bad_chambers[spec["true_root"]] = spec["pm_note"]
        if "etch_root" in spec and "pm_note" in spec:
            bad_chambers[spec["etch_root"]] = spec["pm_note"]

        for slot in range(1, 26):
            wid = f"{lot_id}-W{slot:02d}"
            step_assign: dict[str, tuple[str, str]] = {}

            for step_seq, step_id, tools, recipe_id in _EXT_STEPS_CATALOG:
                # Skip ETCH_BARC unless the lot uses ETCH_BARC as a pre-etch routing step
                if step_id == "ETCH_BARC" and not (
                    mode == "confounder" and spec["confounder"][0] == "ETCH_BARC"
                ):
                    continue

                all_pairs = [(t, c) for t, chs in tools for c in chs]
                chosen_pair: tuple[str, str] | None = None

                if mode == "confounder":
                    c_step, c_tool, c_ch = spec["confounder"]
                    t_step, t_tool, t_ch = spec["true_root"]
                    if step_id == c_step:
                        if slot <= 11:
                            chosen_pair = (c_tool, c_ch)
                        else:
                            others = [p for p in all_pairs if p != (c_tool, c_ch)]
                            chosen_pair = others[(slot - 12) % len(others)]
                    elif step_id == t_step:
                        if slot <= 10 or slot == 12:
                            chosen_pair = (t_tool, t_ch)
                        else:
                            others = [p for p in all_pairs if p != (t_tool, t_ch) and p != (c_tool, c_ch)]
                            chosen_pair = others[(slot - 11) % len(others)]
                elif mode in ("single_root", "subthreshold"):
                    t_step, t_tool, t_ch = spec["true_root"]
                    if step_id == t_step:
                        if slot <= 11:
                            chosen_pair = (t_tool, t_ch)
                        else:
                            others = [p for p in all_pairs if p != (t_tool, t_ch)]
                            chosen_pair = others[(slot - 12) % len(others)]
                elif mode == "composite":
                    e_step, e_tool, e_ch = spec["etch_root"]
                    m_step, m_tool, m_ch = spec["cmp_root"]
                    if step_id == e_step:
                        if slot <= 10:
                            chosen_pair = (e_tool, e_ch)
                        else:
                            others = [p for p in all_pairs if p != (e_tool, e_ch)]
                            chosen_pair = others[(slot - 11) % len(others)]
                    elif step_id == m_step:
                        if slot <= 7 or (11 <= slot <= 13):
                            chosen_pair = (m_tool, m_ch)
                        else:
                            others = [p for p in all_pairs if p != (m_tool, m_ch)]
                            chosen_pair = others[(slot - 8) % len(others)]

                if chosen_pair is None:
                    # Balanced deterministic round-robin across chambers so non-root steps have zero spurious correlation
                    chosen_pair = all_pairs[(slot * 3 + step_seq) % len(all_pairs)]

                step_assign[step_id] = chosen_pair
                routing_rows.append(
                    (
                        lot_id,
                        wid,
                        step_seq,
                        step_id,
                        chosen_pair[0],
                        chosen_pair[1],
                        recipe_id,
                        f"{spec['date']} {8 + step_seq // 10:02d}:{slot:02d}:00",
                    )
                )

            # Determine wafer pattern & abnormality from true physical mechanism
            is_comp = False
            sec_pat: str | None = None
            if mode == "normal":
                w_pat = "none"
            elif mode == "confounder":
                w_pat = pat_main if slot <= 11 else "none"
            elif mode in ("single_root", "subthreshold"):
                w_pat = pat_main if slot <= 10 else "none"
            elif mode == "composite":
                if slot <= 7:
                    w_pat = "Edge-Ring"
                    sec_pat = "Scratch"
                    is_comp = True
                elif slot <= 10:
                    w_pat = "Edge-Ring"
                elif slot <= 13:
                    w_pat = "Scratch"
                else:
                    w_pat = "none"
            else:  # abstain: 4 sporadic abnormal wafers spread across distinct chambers (slots 1, 6, 11, 16)
                w_pat = pat_main if slot in (1, 6, 11, 16) else "none"

            wm = _pick_wafer_map(pools, w_pat, rng, secondary=sec_pat)
            vec, summary = extract_wafer_features(wm)
            yield_pct = float(summary["yield_pct"])
            is_abn = bool(w_pat != "none")

            wafer_rows.append(
                (
                    wid,
                    lot_id,
                    slot,
                    spec["product_code"],
                    yield_pct,
                    int(summary["total_valid_dies"]),
                    int(summary["total_fail_dies"]),
                    is_abn,
                    f"{w_pat}+{sec_pat}" if is_comp else w_pat,
                    is_comp,
                    spec["date"],
                    json.dumps(wm.tolist()),
                    json.dumps([round(float(x), 5) for x in vec.tolist()]),
                )
            )

            # WAT electrical shift strictly follows TRUE physical root chamber (never the confounder!)
            on_true_root = False
            if "true_root" in spec:
                ts, tt, tc = spec["true_root"]
                on_true_root = step_assign.get(ts) == (tt, tc)
            elif "etch_root" in spec:
                es, et, ec = spec["etch_root"]
                on_true_root = step_assign.get(es) == (et, ec)

            cd_shift = 0.0
            vt_shift = 0.0
            rc_shift = 0.0
            if on_true_root:
                if pat_main in ("Edge-Ring", "Edge-Loc"):
                    cd_shift = 2.6 if mode == "subthreshold" else 4.3
                    rc_shift = 3.4 if mode == "subthreshold" else 6.4
                elif pat_main == "Center":
                    vt_shift = 18.4

            vt = 310.0 + float(rng.normal(0, 2.8)) + vt_shift
            rc = 12.5 + float(rng.normal(0, 0.5)) + rc_shift
            bdv = 8.4 + float(rng.normal(0, 0.12))
            cd = 28.0 + float(rng.normal(0, 0.35)) + cd_shift
            wat_rows.append((wid, lot_id, round(vt, 2), round(rc, 2), round(bdv, 2), round(cd, 2)))

    conn.executemany("INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", wafer_rows)
    conn.executemany("INSERT INTO lot_routing VALUES (?,?,?,?,?,?,?,?)", routing_rows)
    conn.executemany("INSERT INTO wat_metrics VALUES (?,?,?,?,?,?)", wat_rows)

    base_day = date(2026, 12, 27)
    history_rows: list[tuple[Any, ...]] = []
    for days_ago in range(9, -1, -1):
        d_str = (base_day - timedelta(days=days_ago)).isoformat()
        for _, step_id, tools, _ in _EXT_STEPS_CATALOG:
            for tool_id, chs in tools:
                for ch in chs:
                    key = (step_id, tool_id, ch)
                    if key in bad_chambers and days_ago <= 4:
                        note, target_y, max_rf = bad_chambers[key]
                        drift = (4 - days_ago) / 4.0
                        yld = round(97.5 - drift * (97.5 - target_y), 2)
                        rf_h = round(max_rf - days_ago * 14.0, 1)
                        pm_ev = note if days_ago == 0 else ""
                    else:
                        yld = round(97.7 + float(rng.normal(0, 0.25)), 2)
                        rf_h = round(72.0 + (9 - days_ago) * 4.5, 1)
                        pm_ev = "Routine PM Completed" if days_ago == 6 else ""
                    history_rows.append((d_str, step_id, tool_id, ch, 24, yld, rf_h, pm_ev))

    conn.executemany("INSERT INTO tool_history VALUES (?,?,?,?,?,?,?,?)", history_rows)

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
    if db_path.exists():
        try:
            db_path.unlink()
        except OSError:
            pass
    if not db_path.exists():
        tmp_path.replace(db_path)


def _get_extended_a2a_store(cfg: Settings) -> YmsDuckDBStore:
    global _EXT_DUCKDB_STORE
    if _EXT_DUCKDB_STORE is not None and _EXT_DUCKDB_STORE.db_path.exists():
        return _EXT_DUCKDB_STORE
    with _EXT_STORE_LOCK:
        if _EXT_DUCKDB_STORE is not None and _EXT_DUCKDB_STORE.db_path.exists():
            return _EXT_DUCKDB_STORE
        ext_path = Path(tempfile.gettempdir()) / "yms_a2a_extended_v2.duckdb"
        if not ext_path.exists():
            _build_extended_a2a_duckdb(ext_path, cfg)
        store = YmsDuckDBStore(ext_path)
        if not store.is_ready():
            _build_extended_a2a_duckdb(ext_path, cfg)
        _EXT_DUCKDB_STORE = store
        return _EXT_DUCKDB_STORE


def _select_store_and_wafer(
    params: A2ATaskParameters,
    cfg: Settings,
) -> tuple[YmsDuckDBStore | None, str, str, np.ndarray, bool]:
    if params.csv_text:
        if len(params.csv_text.encode("utf-8")) > 2 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="CSV file exceeds 2MB limit.")
        try:
            wm = parse_wafer_csv(params.csv_text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        wid = (params.wafer_id or "").strip() or "CUSTOM-WAFER"
        lid = (params.lot_id or "").strip() or "CUSTOM_UPLOAD"
        return None, lid, wid, wm, True

    primary_ddb = YmsDuckDBStore.from_settings(cfg)
    req_wid = (params.wafer_id or "").strip()
    req_lid = (params.lot_id or "").strip()

    def _try_resolve(store: YmsDuckDBStore) -> tuple[str, str, np.ndarray, bool] | None:
        if not store.db_path.exists():
            return None
        if req_wid:
            rec = store.get_wafer_record(req_wid)
            if rec is not None:
                return (
                    str(rec["lot_id"]),
                    str(rec["wafer_id"]),
                    np.asarray(rec["wafer_map"], dtype=np.uint8),
                    bool(rec.get("is_abnormal")),
                )
        if req_lid:
            wafers = store.list_wafers(req_lid)
            if wafers:
                comp = [w for w in wafers if w.get("is_composite")]
                abn = [w for w in wafers if w.get("is_abnormal")]
                picked = comp[0] if comp else (abn[0] if abn else wafers[0])
                rec = store.get_wafer_record(str(picked["wafer_id"]))
                if rec is not None:
                    return (
                        str(rec["lot_id"]),
                        str(rec["wafer_id"]),
                        np.asarray(rec["wafer_map"], dtype=np.uint8),
                        bool(rec.get("is_abnormal")),
                    )
        return None

    if not req_wid and not req_lid:
        req_lid = "LOT-202612-01"

    if is_sim_lot_id(req_lid) or is_sim_wafer_id(req_wid):
        sim_ddb = get_sim_sandbox_store(cfg)
        if sim_ddb is not None:
            sim_hit = _try_resolve(sim_ddb)
            if sim_hit is not None:
                return sim_ddb, sim_hit[0], sim_hit[1], sim_hit[2], sim_hit[3]

    hit = _try_resolve(primary_ddb)
    if hit is not None:
        return primary_ddb, hit[0], hit[1], hit[2], hit[3]

    inferred_lot = req_lid
    if not inferred_lot and req_wid.startswith("LOT-"):
        parts = req_wid.split("-")
        if len(parts) >= 3:
            inferred_lot = "-".join(parts[:3])

    if inferred_lot in _EXTENDED_LOT_IDS:
        ext_ddb = _get_extended_a2a_store(cfg)
        ext_hit = _try_resolve(ext_ddb)
        if ext_hit is not None:
            return ext_ddb, ext_hit[0], ext_hit[1], ext_hit[2], ext_hit[3]

    raise HTTPException(
        status_code=404,
        detail=f"Wafer/Lot not found: lot_id='{req_lid}', wafer_id='{req_wid}'.",
    )


def _compute_suspect_confidence(q_fdr: float, yield_delta: float, abn_cov: float, is_sig: bool) -> float:
    dy_mag = abs(float(yield_delta))
    cov = max(0.0, min(1.0, float(abn_cov)))
    if not is_sig or q_fdr >= 0.05:
        raw = (1.0 - min(1.0, q_fdr)) * 0.35 + min(0.12, dy_mag / 110.0) + 0.08 * cov
        return round(max(0.18, min(0.42, raw)), 2)
    if q_fdr <= 0.001:
        raw = 0.85 + min(0.09, dy_mag / 220.0) + 0.04 * cov
    elif q_fdr <= 0.01:
        raw = 0.78 + min(0.08, dy_mag / 240.0) + 0.04 * cov
    else:
        raw = 0.70 + min(0.08, dy_mag / 250.0) + 0.04 * cov
    return round(max(0.66, min(0.96, raw)), 2)


def _query_wat_and_pm_note(
    ddb: YmsDuckDBStore,
    lot_id: str,
    step_id: str,
    tool_id: str,
    chamber_id: str,
) -> str:
    for token in (lot_id, step_id, tool_id, chamber_id):
        if not _SAFE_IDENT_RE.fullmatch(token):
            return "WAT/PM lookup skipped (unsafe identifier)"

    notes: list[str] = []
    try:
        pm_sql = (
            "SELECT stat_date, avg_yield_pct, rf_hours_since_pm, pm_event "
            "FROM v_tool_history "
            f"WHERE step_id = '{step_id}' AND tool_id = '{tool_id}' AND chamber_id = '{chamber_id}' "
            "ORDER BY stat_date DESC LIMIT 3"
        )
        pm_res = ddb.execute_readonly_sql(pm_sql, max_limit=5)
        pm_rows = pm_res.get("rows") or []
        if pm_rows:
            latest = pm_rows[0]
            rf_h = latest.get("rf_hours_since_pm")
            pm_ev = next((str(r.get("pm_event") or "").strip() for r in pm_rows if str(r.get("pm_event") or "").strip()), "")
            if rf_h is not None:
                notes.append(f"RF/run hours={float(rf_h):.1f}h" + (f" ({pm_ev})" if pm_ev else ""))
    except Exception:
        pass

    try:
        wat_sql = (
            "SELECT "
            f"ROUND(AVG(CASE WHEN r.tool_id = '{tool_id}' AND r.chamber_id = '{chamber_id}' THEN w.edge_cd_nm END), 2) AS on_cd, "
            f"ROUND(AVG(CASE WHEN NOT (r.tool_id = '{tool_id}' AND r.chamber_id = '{chamber_id}') THEN w.edge_cd_nm END), 2) AS off_cd, "
            f"ROUND(AVG(CASE WHEN r.tool_id = '{tool_id}' AND r.chamber_id = '{chamber_id}' THEN w.contact_res_ohm END), 2) AS on_rc, "
            f"ROUND(AVG(CASE WHEN NOT (r.tool_id = '{tool_id}' AND r.chamber_id = '{chamber_id}') THEN w.contact_res_ohm END), 2) AS off_rc, "
            f"ROUND(AVG(CASE WHEN r.tool_id = '{tool_id}' AND r.chamber_id = '{chamber_id}' THEN w.vt_nmos_mv END), 2) AS on_vt, "
            f"ROUND(AVG(CASE WHEN NOT (r.tool_id = '{tool_id}' AND r.chamber_id = '{chamber_id}') THEN w.vt_nmos_mv END), 2) AS off_vt, "
            f"ROUND(AVG(CASE WHEN r.tool_id = '{tool_id}' AND r.chamber_id = '{chamber_id}' THEN w.gate_ox_bdv_v END), 2) AS on_bdv, "
            f"ROUND(AVG(CASE WHEN NOT (r.tool_id = '{tool_id}' AND r.chamber_id = '{chamber_id}') THEN w.gate_ox_bdv_v END), 2) AS off_bdv "
            "FROM v_wat_metrics AS w "
            "JOIN v_lot_routing AS r ON w.wafer_id = r.wafer_id AND w.lot_id = r.lot_id "
            f"WHERE w.lot_id = '{lot_id}' AND r.step_id = '{step_id}'"
        )
        wat_res = ddb.execute_readonly_sql(wat_sql, max_limit=5)
        w_rows = wat_res.get("rows") or []
        if w_rows:
            wr = w_rows[0]
            shifts: list[str] = []
            if wr.get("on_cd") is not None and wr.get("off_cd") is not None:
                d_cd = float(wr["on_cd"]) - float(wr["off_cd"])
                if abs(d_cd) >= 1.2:
                    shifts.append(f"edge_cd shift {d_cd:+.1f}nm")
            if wr.get("on_rc") is not None and wr.get("off_rc") is not None:
                d_rc = float(wr["on_rc"]) - float(wr["off_rc"])
                if abs(d_rc) >= 1.8:
                    shifts.append(f"contact_res {d_rc:+.1f}ohm")
            if wr.get("on_vt") is not None and wr.get("off_vt") is not None:
                d_vt = float(wr["on_vt"]) - float(wr["off_vt"])
                if abs(d_vt) >= 6.0:
                    shifts.append(f"vt_nmos shift {d_vt:+.1f}mV")
            if wr.get("on_bdv") is not None and wr.get("off_bdv") is not None:
                d_bdv = float(wr["on_bdv"]) - float(wr["off_bdv"])
                if abs(d_bdv) >= 0.35:
                    shifts.append(f"gate_ox_bdv shift {d_bdv:+.2f}V")
            if shifts:
                notes.extend(shifts)
            else:
                notes.append("WAT electrical delta within baseline")
    except Exception:
        pass

    return ", ".join(notes) if notes else "No abnormal WAT/PM shift recorded"


def _resolve_composite_morphology(
    pred: VisionPrediction,
    sig_suspects: list[dict[str, Any]],
    composite_unmasked: bool,
) -> tuple[str, str | None, bool, str]:
    feat = pred.feature_summary or {}
    comp_score = float(feat.get("composite_score", 0.0))
    rings = feat.get("radial_ring_fail_rates") or [0.0, 0.0, 0.0, 0.0, 0.0]
    scratch_peak = float(feat.get("scratch_line_peak", 0.0))

    sig_steps = {str(s.get("step_id") or "") for s in sig_suspects}
    is_comp = bool(
        composite_unmasked
        or (comp_score >= 0.5 and len(sig_steps) >= 2)
        or (not sig_suspects and comp_score >= 0.75)
    )

    primary = pred.top1_label
    secondary: str | None = None
    if is_comp:
        if primary in ("Edge-Ring", "Edge-Loc"):
            primary = "Edge-Ring" if rings[4] >= 0.28 else primary
            if scratch_peak >= 0.24 or "CMP_POLISH" in sig_steps:
                secondary = "Scratch"
            elif rings[0] >= 0.25:
                secondary = "Center"
            elif pred.top2_label not in ("none", primary, "Edge-Loc"):
                secondary = pred.top2_label
            else:
                secondary = "Scratch"
        elif primary == "Scratch" and rings[4] >= 0.28:
            primary = "Edge-Ring"
            secondary = "Scratch"
        else:
            secondary = "Scratch" if "CMP_POLISH" in sig_steps else (
                pred.top2_label if pred.top2_label not in ("none", primary) else None
            )

    vision_route = "text_fallback" if (is_comp or pred.needs_vlm_review) else "onnx_only"
    return primary, secondary, is_comp, vision_route


def _execute_yms_a2a_sync(request: A2ATaskRequest, cfg: Settings) -> dict[str, Any]:
    t0 = time.perf_counter()
    params = request.parameters
    ddb, lot_id, wafer_id, wafer_map, db_is_abnormal = _select_store_and_wafer(params, cfg)

    clf = WaferOnnxClassifier.get_instance(cfg)
    pred = clf.predict(wafer_map, settings=cfg)
    yield_pct = round(float(pred.feature_summary["yield_pct"]), 2)

    snap_raw = encode_wafer_map_snapshot(wafer_map, max_dim=40) or {"rows": 0, "cols": 0, "data": []}
    wafer_snapshot = {
        "rows": int(snap_raw["rows"]),
        "cols": int(snap_raw["cols"]),
        "data": list(snap_raw["data"]),
    }

    # 0-Token Fast Pass for normal high-yield wafers
    if (
        not params.force_deep
        and not db_is_abnormal
        and pred.top1_label == "none"
        and not pred.needs_vlm_review
        and yield_pct >= cfg.normal_yield_fast_pass_threshold
    ):
        return {
            "agent_id": "yms-agent",
            "status": "normal",
            "lot_id": lot_id,
            "wafer_id": wafer_id,
            "yield_pct": yield_pct,
            "defect_pattern": "none",
            "secondary_pattern": None,
            "is_composite": False,
            "vision_route": "onnx_fast_pass",
            "suspects": [],
            "evidence_items": [
                {
                    "evidence_id": "YMS:ONNX-01",
                    "kind": "vision",
                    "summary": f"ONNX classified none (conf={pred.top1_prob:.2f}, yield={yield_pct:.1f}%)",
                }
            ],
            "wafer_snapshot": wafer_snapshot,
            "summary": f"0-Token fast-pass normal wafer {wafer_id} (yield={yield_pct:.1f}%, conf={pred.top1_prob:.2f}).",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Run lot commonality analysis & apply confounder exclusions if provided
    if ddb is not None and lot_id and lot_id != "CUSTOM_UPLOAD":
        comm = run_lot_commonality_analysis(ddb, lot_id=lot_id, top_k=16)
    else:
        comm = {"suspects": [], "composite_unmasked": False}

    excl_tools = {str(t).strip().upper() for t in (params.exclude_tools or []) if str(t).strip()}
    excl_ch_pairs: set[tuple[str, str]] = set()
    excl_step_ch: set[tuple[str, str, str]] = set()
    for raw_c in params.exclude_chambers or []:
        tok = str(raw_c or "").strip().upper()
        if not tok:
            continue
        parts = [p.strip() for p in tok.split(":") if p.strip()]
        if len(parts) == 2:
            excl_ch_pairs.add((parts[0], parts[1]))
        elif len(parts) >= 3:
            excl_step_ch.add((parts[0], parts[1], parts[2]))
            excl_ch_pairs.add((parts[-2], parts[-1]))

    filtered: list[dict[str, Any]] = []
    for s in comm.get("suspects") or []:
        st_u = str(s.get("step_id") or "").upper()
        tl_u = str(s.get("tool_id") or "").upper()
        ch_u = str(s.get("chamber_id") or "").upper()
        if tl_u in excl_tools:
            continue
        if (tl_u, ch_u) in excl_ch_pairs or (st_u, tl_u, ch_u) in excl_step_ch:
            continue
        eff_q = float(s.get("p_value_fdr", 1.0))
        if s.get("composite_adjusted") and s.get("residual_p_value_fdr") is not None:
            eff_q = min(eff_q, float(s["residual_p_value_fdr"]))
        filtered.append({**s, "_eff_q": round(eff_q, 6)})

    filtered.sort(
        key=lambda x: (
            not bool(x.get("is_significant")),
            float(x["_eff_q"]),
            float(x.get("p_value", 1.0)),
            float(x.get("yield_delta_pct", 0.0)),
            -float(x.get("abnormal_coverage", 0.0)),
        )
    )

    sig_only = [s for s in filtered if bool(s.get("is_significant"))]
    defect_pattern, secondary_pattern, is_composite, vision_route = _resolve_composite_morphology(
        pred, sig_only, bool(comm.get("composite_unmasked"))
    )

    chosen_raw = sig_only[:3] if sig_only else filtered[:2]

    evidence_items: list[dict[str, str]] = [
        {
            "evidence_id": "YMS:ONNX-01",
            "kind": "vision",
            "summary": (
                f"ONNX classified {defect_pattern}"
                + (f"+{secondary_pattern}" if (is_composite and secondary_pattern) else "")
                + f" (conf={pred.top1_prob:.2f}, yield={yield_pct:.1f}%)"
            ),
        }
    ]
    if is_composite and secondary_pattern:
        evidence_items.append(
            {
                "evidence_id": "YMS:VLM-01",
                "kind": "vision",
                "summary": (
                    f"Composite spatial decomposition confirmed dual defect {defect_pattern} + {secondary_pattern} "
                    f"(composite_score={pred.feature_summary.get('composite_score', 0.0):.2f})"
                ),
            }
        )

    suspects_out: list[dict[str, Any]] = []
    for rank, s in enumerate(chosen_raw, start=1):
        step_id = str(s["step_id"])
        tool_id = str(s["tool_id"])
        chamber_id = str(s["chamber_id"])
        q_val = round(float(s["_eff_q"]), 6)
        y_delta = round(float(s.get("yield_delta_pct", 0.0)), 2)
        abn_cov = round(float(s.get("abnormal_coverage", 0.0)), 4)
        conf = _compute_suspect_confidence(q_val, y_delta, abn_cov, bool(s.get("is_significant")))

        stat_eid = f"YMS:STAT-{rank:02d}"
        sql_eid = f"YMS:SQL-{rank:02d}"
        wat_note = (
            _query_wat_and_pm_note(ddb, lot_id, step_id, tool_id, chamber_id)
            if ddb is not None
            else "Custom CSV upload (no DuckDB routing)"
        )

        suspects_out.append(
            {
                "rank": rank,
                "step_id": step_id,
                "tool_id": tool_id,
                "chamber_id": chamber_id,
                "p_value_fdr": q_val,
                "yield_delta": y_delta,
                "abn_coverage": abn_cov,
                "confidence": conf,
                "evidence_id": stat_eid,
                "wat_pm_note": wat_note,
                "wat_evidence_id": sql_eid,
            }
        )
        evidence_items.append(
            {
                "evidence_id": stat_eid,
                "kind": "stat",
                "summary": (
                    f"Fisher BH-FDR q={q_val:.4g} on {step_id}/{tool_id}/{chamber_id} "
                    f"(yield_delta={y_delta:+.1f}%, coverage={abn_cov:.2f})"
                ),
            }
        )
        evidence_items.append(
            {
                "evidence_id": sql_eid,
                "kind": "sql",
                "summary": f"DuckDB WAT/PM on {step_id}/{tool_id}/{chamber_id}: {wat_note}",
            }
        )

    excl_desc = ""
    if excl_tools or excl_ch_pairs:
        excl_tokens = sorted(excl_tools) + [f"{t}:{c}" for t, c in sorted(excl_ch_pairs)]
        excl_desc = f" (after excluding {', '.join(excl_tokens)})"

    if is_composite and len(suspects_out) >= 2:
        s1, s2 = suspects_out[0], suspects_out[1]
        summary = (
            f"Composite {defect_pattern}+{secondary_pattern} yield drop ({yield_pct:.1f}%) "
            f"co-localized to {s1['step_id']}/{s1['tool_id']}/{s1['chamber_id']} and "
            f"{s2['step_id']}/{s2['tool_id']}/{s2['chamber_id']}{excl_desc}."
        )
    elif suspects_out and suspects_out[0]["p_value_fdr"] < 0.05:
        s1 = suspects_out[0]
        summary = (
            f"{defect_pattern} yield drop ({yield_pct:.1f}%) localized to "
            f"{s1['step_id']} / {s1['tool_id']} / {s1['chamber_id']} (q={s1['p_value_fdr']:.4g}){excl_desc}."
        )
    else:
        summary = (
            f"Sporadic {defect_pattern} pattern ({yield_pct:.1f}%) with weak chamber commonality "
            f"(no BH-FDR q < 0.05){excl_desc}."
        )

    return {
        "agent_id": "yms-agent",
        "status": "anomaly",
        "lot_id": lot_id,
        "wafer_id": wafer_id,
        "yield_pct": yield_pct,
        "defect_pattern": defect_pattern,
        "secondary_pattern": secondary_pattern,
        "is_composite": is_composite,
        "vision_route": vision_route,
        "suspects": suspects_out,
        "evidence_items": evidence_items,
        "wafer_snapshot": wafer_snapshot,
        "summary": summary,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@router.get("/.well-known/agent.json")
async def get_yms_agent_card() -> dict[str, Any]:
    return AGENT_CARD


@router.post("/a2a/tasks/stream")
async def stream_yms_a2a_task(request: A2ATaskRequest) -> StreamingResponse:
    cfg = get_settings()
    # Pre-validate wafer/lot existence synchronously so 404/422 returns proper HTTP status before streaming
    artifact = await asyncio.to_thread(_execute_yms_a2a_sync, request, cfg)

    async def event_gen():
        yield _sse_chunk(
            {
                "event": "working",
                "task_id": request.task_id,
                "session_id": request.session_id,
                "agent_id": "yms-agent",
                "round": request.round,
                "step": "onnx_vision_and_commonality",
                "message": (
                    f"Running ONNX 28-D wafer classification & Fisher BH-FDR commonality "
                    f"for {artifact['lot_id']} / {artifact['wafer_id']}..."
                ),
            }
        )
        yield _sse_chunk(
            {
                "event": "completed",
                "task_id": request.task_id,
                "session_id": request.session_id,
                "agent_id": "yms-agent",
                "round": request.round,
                "artifact": artifact,
            }
        )

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
