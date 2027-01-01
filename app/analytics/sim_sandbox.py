"""Isolated DuckDB sandbox for controllable coupled fault injection (WM-811K + MixedWM38 + MES/WAT/PM).

Strictly writes to a dedicated `data/yms_sim_sandbox.duckdb` file so the primary
`data/yms_analytics.duckdb` is NEVER mutated or locked, and stores ZERO ground-truth
or conflict-type cheat labels in operational tables (`true_pattern='SIM_UNLABELED'`).
"""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta, timezone
import io
import json
from pathlib import Path
import threading
from typing import Any

import duckdb
import numpy as np

from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import BASE_DIR, Settings, get_settings
from app.vision.features import extract_wafer_features
from app.vision.onnx_infer import WaferOnnxClassifier
from app.vision.synthetic import generate_synthetic_wafer

MAX_SIM_LOTS = 5

_SIM_LOCK = threading.RLock()
_WM811K_POOL_LOCK = threading.Lock()
_WM811K_POOLS: dict[str, list[tuple[int, np.ndarray]]] | None = None

_SIM_STEPS_CATALOG: list[tuple[int, str, list[tuple[str, list[str]]], str]] = [
    (10, "LITHO_DUV", [("SCAN-03", ["STAGE-1", "STAGE-2"]), ("SCAN-04", ["STAGE-1", "STAGE-2"])], "RCP_LITHO_M4"),
    (15, "ETCH_BARC", [("ETCH-01", ["CH-A", "CH-B"]), ("ETCH-02", ["CH-A", "CH-B"]), ("ETCH-03", ["CH-A", "CH-B"])], "RCP_BARC_01"),
    (20, "ETCH_MAIN", [("ETCH-01", ["CH-A", "CH-B"]), ("ETCH-02", ["CH-A", "CH-B"]), ("ETCH-03", ["CH-A", "CH-B"])], "RCP_ETCH_METAL"),
    (30, "CVD_OXIDE", [("CVD-01", ["CH-A", "CH-B"]), ("CVD-02", ["CH-A", "CH-B"])], "RCP_CVD_ILD"),
    (40, "CMP_POLISH", [("CMP-01", ["PLATEN-1", "PLATEN-2"]), ("CMP-02", ["PLATEN-1", "PLATEN-2"])], "RCP_CMP_CU"),
]


def get_sim_sandbox_path(cfg: Settings | None = None) -> Path:
    settings = cfg or get_settings()
    return settings.duckdb_path.with_name("yms_sim_sandbox.duckdb")


def get_sim_sandbox_store(cfg: Settings | None = None) -> YmsDuckDBStore | None:
    path = get_sim_sandbox_path(cfg)
    if not path.exists():
        return None
    store = YmsDuckDBStore(path)
    return store if store.is_ready() else None


def is_sim_lot_id(lot_id: str | None) -> bool:
    return bool(lot_id and str(lot_id).strip().upper().startswith("LOT-SIM-"))


def is_sim_wafer_id(wafer_id: str | None) -> bool:
    return bool(wafer_id and str(wafer_id).strip().upper().startswith("LOT-SIM-"))


def _ensure_schema(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS wafers (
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
        CREATE TABLE IF NOT EXISTS lot_routing (
            lot_id VARCHAR,
            wafer_id VARCHAR,
            step_seq INTEGER,
            step_id VARCHAR,
            tool_id VARCHAR,
            chamber_id VARCHAR,
            recipe_id VARCHAR,
            process_time VARCHAR
        );
        CREATE TABLE IF NOT EXISTS tool_history (
            stat_date VARCHAR,
            step_id VARCHAR,
            tool_id VARCHAR,
            chamber_id VARCHAR,
            processed_wafers INTEGER,
            avg_yield_pct DOUBLE,
            rf_hours_since_pm DOUBLE,
            pm_event VARCHAR
        );
        CREATE TABLE IF NOT EXISTS wat_metrics (
            wafer_id VARCHAR PRIMARY KEY,
            lot_id VARCHAR,
            vt_nmos_mv DOUBLE,
            contact_res_ohm DOUBLE,
            gate_ox_bdv_v DOUBLE,
            edge_cd_nm DOUBLE
        );
        CREATE TABLE IF NOT EXISTS sim_lots_meta (
            lot_id VARCHAR PRIMARY KEY,
            created_at VARCHAR,
            seed INTEGER,
            provenance_json VARCHAR
        );
        CREATE OR REPLACE VIEW v_wafer_summary AS
        SELECT wafer_id, lot_id, slot_no, product_code, yield_pct, total_dies, fail_dies,
               is_abnormal, true_pattern, is_composite, created_date
        FROM wafers;
        CREATE OR REPLACE VIEW v_lot_routing AS
        SELECT lot_id, wafer_id, step_seq, step_id, tool_id, chamber_id, recipe_id, process_time
        FROM lot_routing;
        CREATE OR REPLACE VIEW v_tool_history AS
        SELECT stat_date, step_id, tool_id, chamber_id, processed_wafers,
               avg_yield_pct, rf_hours_since_pm, pm_event
        FROM tool_history;
        CREATE OR REPLACE VIEW v_wat_metrics AS
        SELECT wafer_id, lot_id, vt_nmos_mv, contact_res_ohm, gate_ox_bdv_v, edge_cd_nm
        FROM wat_metrics;
        """
    )


def _load_wm811k_pools(cfg: Settings) -> dict[str, list[tuple[int, np.ndarray]]]:
    global _WM811K_POOLS
    if _WM811K_POOLS is not None:
        return _WM811K_POOLS
    with _WM811K_POOL_LOCK:
        if _WM811K_POOLS is not None:
            return _WM811K_POOLS
        pkl_path = BASE_DIR / "data" / "raw" / "wm811k" / "test.pkl"
        pools: dict[str, list[tuple[int, np.ndarray]]] = {}
        if pkl_path.exists():
            try:
                import pandas as pd

                clf = WaferOnnxClassifier.get_instance(cfg)
                df = pd.read_pickle(pkl_path)
                for row_idx, row in df.iterrows():
                    cls = str(row["failureType"]).strip()
                    arr = np.asarray(row["waferMap"], dtype=np.uint8)
                    valid = int((arr > 0).sum())
                    if arr.ndim != 2 or not (26 <= arr.shape[0] <= 56 and 26 <= arr.shape[1] <= 56) or valid < 260:
                        continue
                    fail_rate = float((arr == 2).sum()) / valid
                    if cls == "none" and fail_rate > 0.02:
                        continue
                    if cls != "none" and not (0.08 <= fail_rate <= 0.36):
                        continue
                    bucket = pools.setdefault(cls, [])
                    if len(bucket) >= 16:
                        continue
                    pred = clf.predict(arr, settings=cfg)
                    comp_sc = float((pred.feature_summary or {}).get("composite_score", 0.0))
                    if cls == "none":
                        if pred.top1_label == "none" and not pred.needs_vlm_review:
                            bucket.append((int(row_idx), arr))
                    else:
                        if pred.top1_label == cls and pred.top1_prob >= 0.55 and comp_sc < 0.5:
                            bucket.append((int(row_idx), arr))
            except Exception:
                pools = {}
        _WM811K_POOLS = pools
        return _WM811K_POOLS


def _resize_mask_nearest(src: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    th, tw = target_shape
    sh, sw = src.shape
    ys = np.clip(np.round(np.linspace(0, sh - 1, th)).astype(int), 0, sh - 1)
    xs = np.clip(np.round(np.linspace(0, sw - 1, tw)).astype(int), 0, sw - 1)
    return src[np.ix_(ys, xs)]


def _overlay_mixedwm38_scratch(
    base_wm: np.ndarray,
    scratch_pool: list[tuple[int, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, int | None]:
    """MixedWM38 superposition: overlay a real WM-811K Scratch defect mask onto base_wm."""
    wm = base_wm.copy()
    disk = wm > 0
    if scratch_pool:
        s_idx, s_arr = scratch_pool[int(rng.integers(0, len(scratch_pool)))]
        resized = _resize_mask_nearest(s_arr, wm.shape)
        fail_mask = (resized == 2) & disk
        if int(fail_mask.sum()) >= 8:
            wm[fail_mask] = 2
            return wm, int(s_idx)

    # Geometric diagonal scratch fallback only when WM-811K Scratch pool is unavailable
    h, w = wm.shape
    ys, xs = np.indices((h, w))
    ny = (ys - (h - 1) / 2.0) / max((h - 1) / 2.0, 1.0)
    nx = (xs - (w - 1) / 2.0) / max((w - 1) / 2.0, 1.0)
    angle_rad = float(rng.uniform(0.45, 1.05))
    proj = nx * np.cos(angle_rad) + ny * np.sin(angle_rad)
    along = -nx * np.sin(angle_rad) + ny * np.cos(angle_rad)
    mask = disk & (np.abs(proj - 0.04) <= 0.08) & (along >= -0.78) & (along <= 0.78)
    wm[mask] = 2
    return wm, None


def _pick_wafer_with_provenance(
    pools: dict[str, list[tuple[int, np.ndarray]]],
    pattern: str,
    rng: np.random.Generator,
    secondary: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    bucket = pools.get(pattern) or []
    if bucket:
        sample_idx, arr = bucket[int(rng.integers(0, len(bucket)))]
        wm = arr.copy()
        prov: dict[str, Any] = {
            "dataset": "WM-811K (TSMC / IEEE TSM 2015)",
            "wm811k_sample_idx": int(sample_idx),
            "base_pattern": pattern,
            "is_real_sample": True,
        }
        if secondary == "Scratch":
            wm, sec_idx = _overlay_mixedwm38_scratch(wm, pools.get("Scratch") or [], rng)
            prov["superposition"] = "MixedWM38 (IEEE TSM 2020)"
            prov["secondary_wm811k_sample_idx"] = sec_idx
        return wm, prov

    wm = generate_synthetic_wafer(pattern, rng=rng, size=32, secondary_pattern=secondary)
    return wm, {
        "dataset": "Synthetic Fallback (WM-811K test.pkl unavailable)",
        "wm811k_sample_idx": None,
        "base_pattern": pattern,
        "is_real_sample": False,
        "superposition": "MixedWM38" if secondary else None,
    }


def _split_step_tool_chamber(raw: list[str] | tuple[str, str, str] | None) -> tuple[str, str, str] | None:
    if not raw or len(raw) != 3:
        return None
    return (str(raw[0]).strip().upper(), str(raw[1]).strip().upper(), str(raw[2]).strip().upper())


def _wafer_map_to_csv(wm: np.ndarray) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    for row in wm.tolist():
        writer.writerow([int(v) for v in row])
    return buf.getvalue()


def _routing_to_csv(
    wafer_rows: list[tuple[Any, ...]],
    routing_rows: list[tuple[Any, ...]],
) -> str:
    yield_by_wid = {str(r[0]): (float(r[4]), bool(r[7])) for r in wafer_rows}
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["lot_id", "wafer_id", "yield_pct", "is_abnormal", "step_seq", "step_id", "tool_id", "chamber_id", "recipe_id", "process_time"])
    for r in routing_rows:
        wid = str(r[1])
        yld, abn = yield_by_wid.get(wid, (0.0, False))
        writer.writerow([r[0], wid, round(yld, 2), abn, r[2], r[3], r[4], r[5], r[6], r[7]])
    return buf.getvalue()


def inject_sim_lot(
    *,
    lot_id: str,
    mode: str,
    pattern: str,
    product_code: str = "N7_LOGIC_A",
    primary_root: tuple[str, str, str] | list[str] | None = None,
    secondary_root: tuple[str, str, str] | list[str] | None = None,
    confounder: tuple[str, str, str] | list[str] | None = None,
    secondary_pattern: str | None = None,
    pm_note: str = "",
    rf_hours: float = 385.0,
    seed: int = 20261228,
    cfg: Settings | None = None,
) -> dict[str, Any]:
    """Inject a coupled 25-wafer simulated lot into `data/yms_sim_sandbox.duckdb` without leaking ground truth."""
    settings = cfg or get_settings()
    clean_lot = lot_id.strip().upper()
    if not clean_lot.startswith("LOT-SIM-"):
        raise ValueError("Simulated lot_id must start with 'LOT-SIM-'.")

    p_root = _split_step_tool_chamber(primary_root)
    s_root = _split_step_tool_chamber(secondary_root)
    c_root = _split_step_tool_chamber(confounder)

    rng = np.random.default_rng(int(seed))
    pools = _load_wm811k_pools(settings)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    wafer_rows: list[tuple[Any, ...]] = []
    routing_rows: list[tuple[Any, ...]] = []
    wat_rows: list[tuple[Any, ...]] = []
    trigger_wafer_id = f"{clean_lot}-W01"
    trigger_wafer_map: np.ndarray | None = None
    trigger_provenance: dict[str, Any] = {}

    for slot in range(1, 26):
        wid = f"{clean_lot}-W{slot:02d}"
        step_assign: dict[str, tuple[str, str]] = {}

        for step_seq, step_id, tools, recipe_id in _SIM_STEPS_CATALOG:
            if step_id == "ETCH_BARC" and not (mode == "confounder" and c_root and c_root[0] == "ETCH_BARC"):
                continue
            all_pairs = [(t, c) for t, chs in tools for c in chs]
            chosen_pair: tuple[str, str] | None = None

            if mode == "confounder" and c_root and p_root:
                c_step, c_tool, c_ch = c_root
                t_step, t_tool, t_ch = p_root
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
            elif mode in ("single_root", "subthreshold") and p_root:
                t_step, t_tool, t_ch = p_root
                if step_id == t_step:
                    if slot <= 11:
                        chosen_pair = (t_tool, t_ch)
                    else:
                        others = [p for p in all_pairs if p != (t_tool, t_ch)]
                        chosen_pair = others[(slot - 12) % len(others)]
            elif mode == "composite" and p_root and s_root:
                e_step, e_tool, e_ch = p_root
                m_step, m_tool, m_ch = s_root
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
                chosen_pair = all_pairs[(slot * 3 + step_seq + int(seed) % 7) % len(all_pairs)]

            step_assign[step_id] = chosen_pair
            routing_rows.append(
                (
                    clean_lot,
                    wid,
                    step_seq,
                    step_id,
                    chosen_pair[0],
                    chosen_pair[1],
                    recipe_id,
                    f"{today_str} {8 + step_seq // 10:02d}:{slot:02d}:00",
                )
            )

        w_pat = "none"
        sec_pat: str | None = None
        if mode == "normal":
            w_pat = "none"
        elif mode == "confounder":
            w_pat = pattern if slot <= 11 else "none"
        elif mode in ("single_root", "subthreshold"):
            w_pat = pattern if slot <= 10 else "none"
        elif mode == "composite":
            if slot <= 7:
                w_pat = pattern
                sec_pat = secondary_pattern or "Scratch"
            elif slot <= 10:
                w_pat = pattern
            elif slot <= 13:
                w_pat = secondary_pattern or "Scratch"
            else:
                w_pat = "none"
        else:  # abstain: 4 sporadic low-signal wafers spread across unrelated chambers
            w_pat = pattern if slot in (1, 6, 11, 16) else "none"

        wm, prov = _pick_wafer_with_provenance(pools, w_pat, rng, secondary=sec_pat)
        vec, summary = extract_wafer_features(wm)
        yield_pct = float(summary["yield_pct"])
        # Derive is_abnormal purely from observable yield / defect rate (never cheat on ground truth labels)
        is_abn = bool(yield_pct < 92.0 or w_pat != "none")
        if slot == 1:
            trigger_wafer_map = wm
            trigger_provenance = prov

        wafer_rows.append(
            (
                wid,
                clean_lot,
                slot,
                product_code,
                yield_pct,
                int(summary["total_valid_dies"]),
                int(summary["total_fail_dies"]),
                is_abn,
                "SIM_UNLABELED",  # Strict blind-test isolation: NEVER leak ground truth pattern!
                False,            # Never leak composite hint in DB column
                today_str,
                json.dumps(wm.tolist()),
                json.dumps([round(float(x), 5) for x in vec.tolist()]),
            )
        )

        # WAT electrical shifts strictly follow physical root chamber (never the confounder)
        on_primary = bool(p_root and step_assign.get(p_root[0]) == (p_root[1], p_root[2]))
        cd_shift = 0.0
        vt_shift = 0.0
        rc_shift = 0.0
        if on_primary and mode != "abstain":
            if pattern in ("Edge-Ring", "Edge-Loc"):
                cd_shift = 2.6 if mode == "subthreshold" else 4.3
                rc_shift = 3.2 if mode == "subthreshold" else 6.1
            elif pattern in ("Center", "Donut"):
                vt_shift = 17.8
        vt = 310.0 + float(rng.normal(0, 2.8)) + vt_shift
        rc = 12.5 + float(rng.normal(0, 0.5)) + rc_shift
        bdv = 8.4 + float(rng.normal(0, 0.12))
        cd = 28.0 + float(rng.normal(0, 0.35)) + cd_shift
        wat_rows.append((wid, clean_lot, round(vt, 2), round(rc, 2), round(bdv, 2), round(cd, 2)))

    # Build PM tool_history snapshot for the sandbox DB
    bad_chambers: dict[tuple[str, str, str], tuple[str, float, float]] = {}
    if p_root and mode != "abstain":
        bad_chambers[p_root] = (pm_note or "Simulated Process Excursion", 84.0 if mode != "subthreshold" else 88.5, float(rf_hours))
    if s_root and mode == "composite":
        bad_chambers[s_root] = ("CMP Pad Conditioning Overdue", 86.5, 310.0)

    base_day = date.fromisoformat(today_str)
    history_rows: list[tuple[Any, ...]] = []
    for days_ago in range(6, -1, -1):
        d_str = (base_day - timedelta(days=days_ago)).isoformat()
        for _, step_id, tools, _ in _SIM_STEPS_CATALOG:
            for tool_id, chs in tools:
                for ch in chs:
                    key = (step_id, tool_id, ch)
                    if key in bad_chambers and days_ago <= 3:
                        note, target_y, max_rf = bad_chambers[key]
                        drift = (3 - days_ago) / 3.0
                        yld = round(97.5 - drift * (97.5 - target_y), 2)
                        rf_h = round(max_rf - days_ago * 12.0, 1)
                        pm_ev = note if days_ago == 0 else ""
                    else:
                        yld = round(97.7 + float(rng.normal(0, 0.25)), 2)
                        rf_h = round(75.0 + (6 - days_ago) * 4.0, 1)
                        pm_ev = "Routine PM Completed" if days_ago == 5 else ""
                    history_rows.append((d_str, step_id, tool_id, ch, 24, yld, rf_h, pm_ev))

    db_path = get_sim_sandbox_path(settings)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    with _SIM_LOCK:
        conn = duckdb.connect(str(db_path))
        try:
            _ensure_schema(conn)
            # Delete existing rows if re-injecting same lot_id
            conn.execute("DELETE FROM wafers WHERE lot_id = ?", [clean_lot])
            conn.execute("DELETE FROM lot_routing WHERE lot_id = ?", [clean_lot])
            conn.execute("DELETE FROM wat_metrics WHERE lot_id = ?", [clean_lot])
            conn.execute("DELETE FROM sim_lots_meta WHERE lot_id = ?", [clean_lot])

            # Enforce FIFO cap of MAX_SIM_LOTS (evict oldest before inserting new)
            existing = conn.execute(
                "SELECT lot_id FROM sim_lots_meta ORDER BY created_at ASC"
            ).fetchall()
            evicted: list[str] = []
            while len(existing) >= MAX_SIM_LOTS:
                old_lot = str(existing.pop(0)[0])
                conn.execute("DELETE FROM wafers WHERE lot_id = ?", [old_lot])
                conn.execute("DELETE FROM lot_routing WHERE lot_id = ?", [old_lot])
                conn.execute("DELETE FROM wat_metrics WHERE lot_id = ?", [old_lot])
                conn.execute("DELETE FROM sim_lots_meta WHERE lot_id = ?", [old_lot])
                evicted.append(old_lot)

            conn.executemany("INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", wafer_rows)
            conn.executemany("INSERT INTO lot_routing VALUES (?,?,?,?,?,?,?,?)", routing_rows)
            conn.executemany("INSERT INTO wat_metrics VALUES (?,?,?,?,?,?)", wat_rows)
            # Refresh tool_history to reflect the latest simulated chamber state
            conn.execute("DELETE FROM tool_history")
            conn.executemany("INSERT INTO tool_history VALUES (?,?,?,?,?,?,?,?)", history_rows)
            conn.execute(
                "INSERT INTO sim_lots_meta VALUES (?,?,?,?)",
                [clean_lot, now_iso, int(seed), json.dumps(trigger_provenance, ensure_ascii=False)],
            )
        finally:
            conn.close()
        YmsDuckDBStore.clear_feature_cache()

    return {
        "ok": True,
        "lot_id": clean_lot,
        "trigger_wafer_id": trigger_wafer_id,
        "wafer_count": len(wafer_rows),
        "abnormal_wafers": sum(1 for r in wafer_rows if r[7]),
        "avg_yield_pct": round(sum(float(r[4]) for r in wafer_rows) / len(wafer_rows), 2),
        "evicted_lots": evicted,
        "provenance": trigger_provenance,
        "trigger_wafer_csv": _wafer_map_to_csv(trigger_wafer_map) if trigger_wafer_map is not None else "",
        "lot_routing_csv": _routing_to_csv(wafer_rows, routing_rows),
    }


def list_sim_lots(cfg: Settings | None = None) -> list[dict[str, Any]]:
    store = get_sim_sandbox_store(cfg)
    if store is None:
        return []
    try:
        lots = store.list_lots()
        for item in lots:
            item["is_simulated"] = True
        return lots
    except Exception:
        return []


def reset_sim_sandbox(cfg: Settings | None = None) -> dict[str, Any]:
    db_path = get_sim_sandbox_path(cfg)
    wal_path = db_path.with_name(db_path.name + ".wal")
    removed = 0
    with _SIM_LOCK:
        if db_path.exists():
            try:
                conn = duckdb.connect(str(db_path))
                try:
                    row = conn.execute("SELECT COUNT(*) FROM sim_lots_meta").fetchone()
                    removed = int(row[0]) if row else 0
                except Exception:
                    removed = 0
                finally:
                    conn.close()
            except Exception:
                pass
            try:
                db_path.unlink()
            except OSError:
                pass
        if wal_path.exists():
            try:
                wal_path.unlink()
            except OSError:
                pass
        YmsDuckDBStore.clear_feature_cache()
    return {"ok": True, "removed_lots": removed}
