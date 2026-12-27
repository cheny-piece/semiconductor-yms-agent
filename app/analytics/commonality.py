from __future__ import annotations

import math
from typing import Any

from scipy.stats import fisher_exact

from app.analytics.duckdb_store import YmsDuckDBStore


def _safe_yield_float(raw: Any) -> float | None:
    """Parse yield percentage into a finite float, returning None for missing or non-numeric values."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        if isinstance(raw, str):
            cleaned = raw.strip().rstrip("%").strip()
            if not cleaned:
                return None
            val = float(cleaned)
        else:
            val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return val if math.isfinite(val) else None


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    q_sorted = [1.0] * m
    for rank, (_, p_val) in enumerate(indexed, start=1):
        q_sorted[rank - 1] = min(1.0, (m / rank) * float(p_val))
    for rank in range(m - 2, -1, -1):
        q_sorted[rank] = min(q_sorted[rank], q_sorted[rank + 1])
    adjusted = [1.0] * m
    for sorted_idx, (orig_idx, _) in enumerate(indexed):
        adjusted[orig_idx] = q_sorted[sorted_idx]
    return adjusted


def _evaluate_chamber_in_universe(
    w_set: set[str],
    universe: set[str],
    abn_set: set[str],
    norm_set: set[str],
    wafer_info: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute Fisher's exact test and yield delta for one chamber within a wafer subset."""
    u_abn = abn_set & universe
    u_norm = norm_set & universe
    u_w = w_set & universe
    n_abn = len(u_abn)
    n_norm = len(u_norm)

    a = len(u_w & u_abn)
    b = n_abn - a
    c = len(u_w & u_norm)
    d = n_norm - c

    if n_abn == 0 or n_norm == 0 or (a + c) == 0 or (b + d) == 0:
        p_val = 1.0
        odds = 1.0
    else:
        odds_raw, p_raw = fisher_exact([[a, b], [c, d]], alternative="greater")
        p_val = float(p_raw) if math.isfinite(p_raw) else 1.0
        if math.isinf(odds_raw):
            odds = 999.0
        elif math.isnan(odds_raw):
            odds = 1.0
        else:
            odds = float(odds_raw)

    on_yields = [
        wafer_info[w]["yield_pct"]
        for w in u_w
        if w in wafer_info and wafer_info[w]["yield_pct"] is not None
    ]
    off_yields = [
        wafer_info[w]["yield_pct"]
        for w in universe
        if w not in u_w and w in wafer_info and wafer_info[w]["yield_pct"] is not None
    ]
    mean_on = sum(on_yields) / len(on_yields) if on_yields else 0.0
    mean_off = sum(off_yields) / len(off_yields) if off_yields else mean_on
    yield_delta = round(mean_on - mean_off, 2)

    abn_coverage = round(a / n_abn, 4) if n_abn > 0 else 0.0
    chamber_abn_rate = round(a / (a + c), 4) if (a + c) > 0 else 0.0
    return {
        "a": a,
        "c": c,
        "p_value": p_val,
        "odds_ratio": odds,
        "abn_coverage": abn_coverage,
        "chamber_abn_rate": chamber_abn_rate,
        "mean_on": mean_on,
        "mean_off": mean_off,
        "yield_delta": yield_delta,
    }


def _compute_lot_commonality(
    lot_id: str,
    wafer_rows: list[tuple[Any, ...]],
    routing_rows: list[tuple[Any, ...]],
    top_k: int = 6,
) -> dict[str, Any]:
    if not wafer_rows:
        return {
            "lot_id": lot_id,
            "total_wafers": 0,
            "abnormal_wafers": 0,
            "normal_wafers": 0,
            "tested_chambers": 0,
            "fdr_method": "benjamini_hochberg",
            "composite_unmasked": False,
            "suspects": [],
        }

    wafer_info = {
        str(wid): {"yield_pct": _safe_yield_float(yld), "is_abnormal": bool(abn)}
        for wid, yld, abn in wafer_rows
    }
    abn_set = {w for w, info in wafer_info.items() if info["is_abnormal"]}
    norm_set = {w for w, info in wafer_info.items() if not info["is_abnormal"]}

    chamber_wafers: dict[tuple[int, str, str, str], set[str]] = {}
    for wid, step_seq, step_id, tool_id, chamber_id in routing_rows:
        key = (int(step_seq), str(step_id), str(tool_id), str(chamber_id))
        chamber_wafers.setdefault(key, set()).add(str(wid))

    n_abn = len(abn_set)
    n_norm = len(norm_set)
    full_universe = set(wafer_info.keys())
    chamber_items = list(chamber_wafers.items())
    if not chamber_items:
        return {
            "lot_id": lot_id,
            "total_wafers": len(wafer_rows),
            "abnormal_wafers": n_abn,
            "normal_wafers": n_norm,
            "tested_chambers": 0,
            "fdr_method": "benjamini_hochberg",
            "composite_unmasked": False,
            "suspects": [],
        }

    primary_stats = [
        _evaluate_chamber_in_universe(w_set, full_universe, abn_set, norm_set, wafer_info)
        for _, w_set in chamber_items
    ]
    primary_fdrs = _benjamini_hochberg([st["p_value"] for st in primary_stats])

    suspects: list[dict[str, Any]] = []
    for idx, ((step_seq, step_id, tool_id, chamber_id), _) in enumerate(chamber_items):
        st = primary_stats[idx]
        q_val = primary_fdrs[idx]
        is_sig = (q_val < 0.05) and (st["yield_delta"] < -2.0)
        suspects.append(
            {
                "step_seq": step_seq,
                "step_id": step_id,
                "tool_id": tool_id,
                "chamber_id": chamber_id,
                "abnormal_on_chamber": st["a"],
                "total_on_chamber": st["a"] + st["c"],
                "abnormal_coverage": st["abn_coverage"],
                "chamber_abnormal_rate": st["chamber_abn_rate"],
                "mean_yield_on_chamber": round(st["mean_on"], 2),
                "mean_yield_others": round(st["mean_off"], 2),
                "yield_delta_raw_pct": st["yield_delta"],
                "yield_delta_pct": st["yield_delta"],
                "p_value": round(st["p_value"], 6),
                "p_value_fdr": round(q_val, 6),
                "odds_ratio": round(st["odds_ratio"], 2),
                "composite_adjusted": False,
                "is_significant": is_sig,
                "_eff_fdr": q_val,
                "_eff_p": st["p_value"],
            }
        )

    # Composite dual-chamber unmasking:
    # When two independent chambers cause failures on disjoint or partially overlapping wafers,
    # each chamber's failures sit in the other's `b` cell and dilute `mean_yield_others`.
    composite_unmasked = False
    normal_yields = [
        wafer_info[w]["yield_pct"]
        for w in norm_set
        if wafer_info[w]["yield_pct"] is not None
    ]
    mean_normal = sum(normal_yields) / len(normal_yields) if normal_yields else 0.0
    if n_abn >= 5 and n_norm >= 2 and len(suspects) >= 2:
        anchor_idx = min(
            range(len(suspects)),
            key=lambda i: (
                not suspects[i]["is_significant"],
                suspects[i]["_eff_fdr"],
                suspects[i]["_eff_p"],
                suspects[i]["yield_delta_raw_pct"],
                -suspects[i]["abnormal_coverage"],
            ),
        )
        anchor = suspects[anchor_idx]
        anchor_delta_vs_normal = anchor["mean_yield_on_chamber"] - mean_normal
        anchor_is_credible = anchor["is_significant"] or (
            anchor["abnormal_on_chamber"] >= 3
            and primary_stats[anchor_idx]["p_value"] < 0.05
            and (anchor["yield_delta_raw_pct"] < -2.0 or anchor_delta_vs_normal < -2.0)
        ) or (
            n_abn >= 6
            and anchor["abnormal_on_chamber"] >= 4
            and anchor["chamber_abnormal_rate"] >= 0.6
            and primary_stats[anchor_idx]["p_value"] < 0.15
            and anchor_delta_vs_normal < -2.0
        )

        if anchor_is_credible:
            anchor_abn = abn_set & chamber_items[anchor_idx][1]
            res_universe = full_universe - anchor_abn
            res_indices = [i for i in range(len(suspects)) if i != anchor_idx]
            res_stats = [
                _evaluate_chamber_in_universe(chamber_items[i][1], res_universe, abn_set, norm_set, wafer_info)
                for i in res_indices
            ]
            res_fdrs = _benjamini_hochberg([st["p_value"] for st in res_stats])

            confirmed_secondary: list[tuple[int, dict[str, Any], float]] = []
            for pos, i in enumerate(res_indices):
                r_st = res_stats[pos]
                r_q = res_fdrs[pos]
                if r_st["a"] >= 3 and r_q < 0.05 and r_st["yield_delta"] < -2.0:
                    confirmed_secondary.append((i, r_st, r_q))

            if confirmed_secondary:
                composite_unmasked = True
                # Identify top secondary root chamber to symmetrically un-dilute anchor as well
                confirmed_secondary.sort(
                    key=lambda item: (item[2], item[1]["p_value"], item[1]["yield_delta"], -item[1]["abn_coverage"])
                )
                sec_idx, _, _ = confirmed_secondary[0]
                sec_abn = abn_set & chamber_items[sec_idx][1]

                # Update confirmed secondary chamber(s)
                for idx_s, r_st, r_q in confirmed_secondary:
                    competing_abn = anchor_abn - chamber_items[idx_s][1]
                    clean_off_yields = [
                        wafer_info[w]["yield_pct"]
                        for w in (full_universe - chamber_items[idx_s][1] - competing_abn)
                        if w in wafer_info and wafer_info[w]["yield_pct"] is not None
                    ]
                    mean_off_clean = (
                        sum(clean_off_yields) / len(clean_off_yields)
                        if clean_off_yields
                        else suspects[idx_s]["mean_yield_others"]
                    )
                    clean_delta = round(primary_stats[idx_s]["mean_on"] - mean_off_clean, 2)
                    suspects[idx_s]["mean_yield_others"] = round(mean_off_clean, 2)
                    suspects[idx_s]["yield_delta_pct"] = clean_delta
                    suspects[idx_s]["residual_p_value"] = round(r_st["p_value"], 6)
                    suspects[idx_s]["residual_p_value_fdr"] = round(r_q, 6)
                    suspects[idx_s]["composite_adjusted"] = True
                    suspects[idx_s]["is_significant"] = clean_delta < -2.0
                    suspects[idx_s]["_eff_fdr"] = min(suspects[idx_s]["_eff_fdr"], r_q)
                    suspects[idx_s]["_eff_p"] = min(suspects[idx_s]["_eff_p"], r_st["p_value"])

                # Symmetrically un-dilute anchor against secondary root chamber's exclusive failures
                clean_anchor_universe = full_universe - sec_abn
                anchor_clean_peers = [
                    _evaluate_chamber_in_universe(
                        chamber_items[i][1], clean_anchor_universe, abn_set, norm_set, wafer_info
                    )
                    for i in range(len(suspects))
                    if i != sec_idx
                ]
                anchor_peer_indices = [i for i in range(len(suspects)) if i != sec_idx]
                anchor_clean_fdrs = _benjamini_hochberg([st["p_value"] for st in anchor_clean_peers])
                anchor_pos = anchor_peer_indices.index(anchor_idx)
                a_clean_st = anchor_clean_peers[anchor_pos]
                a_clean_q = anchor_clean_fdrs[anchor_pos]

                competing_for_anchor = sec_abn - chamber_items[anchor_idx][1]
                clean_anchor_off = [
                    wafer_info[w]["yield_pct"]
                    for w in (full_universe - chamber_items[anchor_idx][1] - competing_for_anchor)
                    if w in wafer_info and wafer_info[w]["yield_pct"] is not None
                ]
                mean_anchor_off = (
                    sum(clean_anchor_off) / len(clean_anchor_off)
                    if clean_anchor_off
                    else anchor["mean_yield_others"]
                )
                clean_anchor_delta = round(primary_stats[anchor_idx]["mean_on"] - mean_anchor_off, 2)
                anchor["mean_yield_others"] = round(mean_anchor_off, 2)
                anchor["yield_delta_pct"] = clean_anchor_delta
                anchor["residual_p_value"] = round(a_clean_st["p_value"], 6)
                anchor["residual_p_value_fdr"] = round(a_clean_q, 6)
                anchor["composite_adjusted"] = True
                anchor["is_significant"] = anchor["is_significant"] or (
                    a_clean_q < 0.05 and clean_anchor_delta < -2.0
                )
                anchor["_eff_fdr"] = min(anchor["_eff_fdr"], a_clean_q)
                anchor["_eff_p"] = min(anchor["_eff_p"], a_clean_st["p_value"])

    suspects.sort(
        key=lambda x: (
            not x["is_significant"],
            x["_eff_fdr"],
            x["_eff_p"],
            x["yield_delta_pct"],
            -x["abnormal_coverage"],
        )
    )
    safe_top_k = max(1, int(top_k))
    top_suspects = suspects[:safe_top_k]
    for idx, item in enumerate(top_suspects, start=1):
        item.pop("_eff_fdr", None)
        item.pop("_eff_p", None)
        item["evidence_id"] = f"STAT-{idx:02d}"

    return {
        "lot_id": lot_id,
        "total_wafers": len(wafer_rows),
        "abnormal_wafers": n_abn,
        "normal_wafers": n_norm,
        "tested_chambers": len(suspects),
        "fdr_method": "benjamini_hochberg",
        "composite_unmasked": composite_unmasked,
        "suspects": top_suspects,
    }


def _try_db_signature(store: YmsDuckDBStore) -> tuple[str, int, int, int, int, int] | None:
    sig_fn = getattr(store, "_db_file_signature", None)
    if not callable(sig_fn):
        return None
    return sig_fn()


def run_lot_commonality_analysis(
    store: YmsDuckDBStore,
    lot_id: str,
    top_k: int = 6,
) -> dict[str, Any]:
    """Run Fisher's exact test with BH-FDR correction, composite unmasking, and mtime-keyed caching."""
    safe_top_k = max(1, int(top_k))
    sig = _try_db_signature(store)
    if sig is not None and hasattr(store, "_get_cached_lot_commonality"):
        cached = store._get_cached_lot_commonality(sig, lot_id, safe_top_k)
        if cached is not None:
            return cached

    with store._connect() as conn:
        wafer_rows = conn.execute(
            """
            SELECT wafer_id, yield_pct, is_abnormal
            FROM v_wafer_summary
            WHERE lot_id = ?
            """,
            [lot_id],
        ).fetchall()
        routing_rows = (
            conn.execute(
                """
                SELECT wafer_id, step_seq, step_id, tool_id, chamber_id
                FROM v_lot_routing
                WHERE lot_id = ?
                """,
                [lot_id],
            ).fetchall()
            if wafer_rows
            else []
        )
    result = _compute_lot_commonality(lot_id, wafer_rows, routing_rows, top_k=safe_top_k)
    if sig is not None and hasattr(store, "_put_cached_lot_commonality"):
        store._put_cached_lot_commonality(sig, lot_id, safe_top_k, result)
    return result


def run_lot_commonality_with_wafer_routing(
    store: YmsDuckDBStore,
    lot_id: str,
    wafer_id: str,
    top_k: int = 6,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run lot commonality and fetch a single wafer's full MES routing with mtime-keyed caching."""
    safe_top_k = max(1, int(top_k))
    sig = _try_db_signature(store)
    cached_comm = (
        store._get_cached_lot_commonality(sig, lot_id, safe_top_k)
        if sig is not None and hasattr(store, "_get_cached_lot_commonality")
        else None
    )
    cached_routing = (
        store._get_cached_wafer_routing(sig, wafer_id)
        if sig is not None and hasattr(store, "_get_cached_wafer_routing")
        else None
    )
    if cached_comm is not None and cached_routing is not None:
        return cached_comm, cached_routing

    commonality = cached_comm
    wafer_routing = cached_routing
    wafer_exists_for_empty_routing = False
    with store._connect() as conn:
        wafer_ids_in_lot: set[str] = set()
        if commonality is None:
            wafer_rows = conn.execute(
                """
                SELECT wafer_id, yield_pct, is_abnormal
                FROM v_wafer_summary
                WHERE lot_id = ?
                """,
                [lot_id],
            ).fetchall()
            wafer_ids_in_lot = {str(r[0]) for r in wafer_rows}
            routing_rows = (
                conn.execute(
                    """
                    SELECT wafer_id, step_seq, step_id, tool_id, chamber_id
                    FROM v_lot_routing
                    WHERE lot_id = ?
                    """,
                    [lot_id],
                ).fetchall()
                if wafer_rows
                else []
            )
            commonality = _compute_lot_commonality(lot_id, wafer_rows, routing_rows, top_k=safe_top_k)
        if wafer_routing is None:
            cur = conn.execute(
                """
                SELECT step_seq, step_id, tool_id, chamber_id, recipe_id, process_time
                FROM v_lot_routing
                WHERE wafer_id = ?
                ORDER BY step_seq
                """,
                [wafer_id],
            )
            cols = [d[0] for d in cur.description]
            wafer_routing = [dict(zip(cols, r)) for r in cur.fetchall()]
            if not wafer_routing and sig is not None:
                if str(wafer_id) in wafer_ids_in_lot:
                    wafer_exists_for_empty_routing = True
                else:
                    wafer_exists_for_empty_routing = (
                        conn.execute(
                            "SELECT 1 FROM wafers WHERE wafer_id = ? LIMIT 1",
                            [wafer_id],
                        ).fetchone()
                        is not None
                    )

    if cached_comm is None and sig is not None and hasattr(store, "_put_cached_lot_commonality"):
        store._put_cached_lot_commonality(sig, lot_id, safe_top_k, commonality)
    if cached_routing is None and sig is not None and hasattr(store, "_put_cached_wafer_routing"):
        if wafer_routing:
            store._put_cached_wafer_routing(sig, wafer_id, wafer_routing)
        elif wafer_exists_for_empty_routing:
            store._put_cached_wafer_routing(sig, wafer_id, wafer_routing, allow_empty=True)

    return commonality, wafer_routing
