from __future__ import annotations

from typing import Any

from scipy.stats import fisher_exact

from app.analytics.duckdb_store import YmsDuckDBStore


def run_lot_commonality_analysis(
    store: YmsDuckDBStore,
    lot_id: str,
    top_k: int = 6,
) -> dict[str, Any]:
    """Run deterministic Fisher's exact test across all (step_id, tool_id, chamber_id) in a lot."""
    with store._connect() as conn:
        wafer_rows = conn.execute(
            """
            SELECT wafer_id, yield_pct, is_abnormal
            FROM v_wafer_summary
            WHERE lot_id = ?
            """,
            [lot_id],
        ).fetchall()

        if not wafer_rows:
            return {
                "lot_id": lot_id,
                "total_wafers": 0,
                "abnormal_wafers": 0,
                "normal_wafers": 0,
                "suspects": [],
            }

        wafer_info = {
            wid: {"yield_pct": float(yld), "is_abnormal": bool(abn)}
            for wid, yld, abn in wafer_rows
        }
        abn_set = {w for w, info in wafer_info.items() if info["is_abnormal"]}
        norm_set = {w for w, info in wafer_info.items() if not info["is_abnormal"]}

        routing_rows = conn.execute(
            """
            SELECT wafer_id, step_seq, step_id, tool_id, chamber_id
            FROM v_lot_routing
            WHERE lot_id = ?
            """,
            [lot_id],
        ).fetchall()

    chamber_wafers: dict[tuple[int, str, str, str], set[str]] = {}
    for wid, step_seq, step_id, tool_id, chamber_id in routing_rows:
        key = (int(step_seq), str(step_id), str(tool_id), str(chamber_id))
        chamber_wafers.setdefault(key, set()).add(str(wid))

    suspects: list[dict[str, Any]] = []
    n_abn = len(abn_set)
    n_norm = len(norm_set)

    for (step_seq, step_id, tool_id, chamber_id), w_set in chamber_wafers.items():
        a = len(w_set & abn_set)
        b = n_abn - a
        c = len(w_set & norm_set)
        d = n_norm - c

        if n_abn == 0 or (a + c) == 0:
            p_val = 1.0
            odds = 1.0
        else:
            odds_raw, p_raw = fisher_exact([[a, b], [c, d]], alternative="greater")
            p_val = float(p_raw)
            odds = 999.0 if odds_raw == float("inf") else float(odds_raw)

        on_yields = [wafer_info[w]["yield_pct"] for w in w_set if w in wafer_info]
        off_yields = [wafer_info[w]["yield_pct"] for w in wafer_info if w not in w_set]
        mean_on = sum(on_yields) / len(on_yields) if on_yields else 0.0
        mean_off = sum(off_yields) / len(off_yields) if off_yields else mean_on
        yield_delta = round(mean_on - mean_off, 2)

        abn_coverage = round(a / n_abn, 4) if n_abn > 0 else 0.0
        chamber_abn_rate = round(a / (a + c), 4) if (a + c) > 0 else 0.0

        suspects.append(
            {
                "step_seq": step_seq,
                "step_id": step_id,
                "tool_id": tool_id,
                "chamber_id": chamber_id,
                "abnormal_on_chamber": a,
                "total_on_chamber": a + c,
                "abnormal_coverage": abn_coverage,
                "chamber_abnormal_rate": chamber_abn_rate,
                "mean_yield_on_chamber": round(mean_on, 2),
                "mean_yield_others": round(mean_off, 2),
                "yield_delta_pct": yield_delta,
                "p_value": round(p_val, 6),
                "odds_ratio": round(odds, 2),
                "is_significant": p_val < 0.05 and yield_delta < -2.0,
            }
        )

    suspects.sort(key=lambda x: (x["p_value"], x["yield_delta_pct"], -x["abnormal_coverage"]))
    top_suspects = suspects[:top_k]
    for idx, item in enumerate(top_suspects, start=1):
        item["evidence_id"] = f"STAT-{idx:02d}"

    return {
        "lot_id": lot_id,
        "total_wafers": len(wafer_rows),
        "abnormal_wafers": n_abn,
        "normal_wafers": n_norm,
        "suspects": top_suspects,
    }
