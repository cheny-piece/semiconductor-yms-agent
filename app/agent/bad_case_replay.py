from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from app.agent.knowledge import (
    DEFAULT_PITFALL_POOL_LIMIT,
    DEFAULT_VERIFIED_CASE_POOL_LIMIT,
    search_knowledge_and_cases,
)
from app.analytics.commonality import run_lot_commonality_analysis
from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import Settings, get_settings
from app.db.sqlite_store import YmsSqliteStore
from app.utils import is_custom_upload_lot, normalize_lot_id
from app.vision.onnx_infer import WaferOnnxClassifier


def _safe_yield_pct(raw: Any) -> float | None:
    """Parse yield percentage into a finite rounded float, or None if invalid/non-numeric."""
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
    return round(val, 2) if math.isfinite(val) else None


def _split_pattern_components(pattern: str | None) -> list[str]:
    """Split a single or composite ('A+B') defect pattern string into non-empty trimmed components."""
    if not pattern:
        return []
    return [part.strip() for part in str(pattern).split("+") if part.strip()]


def _onnx_matches_ground_truth(replay_pattern: str | None, true_pattern: str | None) -> tuple[bool | None, bool]:
    """Evaluate single-label ONNX prediction against single or composite ('A+B') ground truth.

    Returns (matches_or_none, truth_is_composite):
    - Single-label truth ('Edge-Ring'): exact component match required.
    - Composite truth ('Edge-Ring+Scratch'): single-label ONNX counts as matching if its top-1
      prediction hits any constituent defect component (never partial substrings).
    - Empty / separator-only truth ('', ' + '): returns (None, False) so it is not scored.
    """
    components = _split_pattern_components(true_pattern)
    if not components:
        return None, False
    truth_is_composite = len(components) > 1
    pred_clean = str(replay_pattern or "").strip()
    if not pred_clean:
        return False, truth_is_composite
    pred_lower = pred_clean.lower()
    matched = any(pred_lower == comp.lower() for comp in components)
    return matched, truth_is_composite


def _has_pattern_changed(replay_pattern: str | None, orig_pattern: str | None) -> bool:
    """Compare single-label ONNX replay prediction against original single or composite ('A+B') pattern.

    Mirrors `_onnx_matches_ground_truth` component semantics so composite originals ('Edge-Ring+Scratch')
    are not falsely flagged as changed when single-label ONNX reproduces a constituent component:
    - Empty or separator-only original/replay pattern -> False.
    - Single original pattern: changed iff replay differs case-insensitively.
    - Composite original pattern: changed iff replay matches NONE of the constituent components
      (never partial substrings like 'Loc' matching 'Edge-Loc').
    """
    orig_components = _split_pattern_components(orig_pattern)
    if not orig_components:
        return False
    pred_clean = str(replay_pattern or "").strip()
    if not pred_clean:
        return False
    pred_lower = pred_clean.lower()
    return not any(pred_lower == comp.lower() for comp in orig_components)


def _load_onnx_classifier_safe(cfg: Settings) -> tuple[WaferOnnxClassifier | None, bool]:
    """Safely load/probe the ONNX classifier, degrading cleanly on missing, 0-byte, or corrupted models."""
    model_path = getattr(cfg, "onnx_model_path", None)
    if model_path is not None:
        try:
            p = Path(model_path)
            if not p.is_file() or p.stat().st_size <= 0:
                return None, False
        except OSError:
            return None, False
    try:
        clf = WaferOnnxClassifier.get_instance(cfg)
        return clf, clf is not None
    except Exception:
        return None, False


def _format_suspect_entry(suspect: dict[str, Any]) -> dict[str, Any]:
    """Serialize one commonality suspect cleanly for bad-case replay output."""
    entry: dict[str, Any] = {
        "step_id": suspect.get("step_id"),
        "tool_id": suspect.get("tool_id"),
        "chamber_id": suspect.get("chamber_id"),
        "p_value": suspect.get("p_value"),
        "p_value_fdr": suspect.get("p_value_fdr"),
        "yield_delta_pct": suspect.get("yield_delta_pct"),
        "composite_adjusted": bool(suspect.get("composite_adjusted")),
        "is_significant": bool(suspect.get("is_significant")),
    }
    if suspect.get("residual_p_value_fdr") is not None:
        entry["residual_p_value_fdr"] = suspect.get("residual_p_value_fdr")
    return entry


def load_bad_cases_jsonl(jsonl_path: Path, limit: int = 200) -> list[dict[str, Any]]:
    """Load structured bad-case records from an exported JSONL file."""
    safe_limit = max(1, min(int(limit), 500))
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Bad-case JSONL file not found: {jsonl_path}")

    items: list[dict[str, Any]] = []
    for raw_line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        obj["yield_pct"] = _safe_yield_pct(obj.get("yield_pct"))
        hyps = obj.get("root_cause_hypotheses")
        hyps_list = hyps if isinstance(hyps, list) else []
        top_h = hyps_list[0] if hyps_list and isinstance(hyps_list[0], dict) else {}
        if "root_step" not in obj:
            obj["root_step"] = str(top_h.get("step_id") or "")
        if "root_tool" not in obj:
            obj["root_tool"] = str(top_h.get("tool_id") or "")
        if "root_chamber" not in obj:
            obj["root_chamber"] = str(top_h.get("chamber_id") or "")
        items.append(obj)
        if len(items) >= safe_limit:
            break
    return items


def _probe_duckdb_available(duckdb_store: Any, *, allow_connect_probe: bool) -> bool:
    """Verify DuckDB availability without adding an extra cold connection when replay will query DuckDB anyway."""
    db_path = getattr(duckdb_store, "db_path", None)
    if db_path is not None:
        try:
            p = Path(db_path)
            if not p.is_file() or p.stat().st_size <= 0:
                return False
        except OSError:
            return False
    if allow_connect_probe:
        is_ready_fn = getattr(duckdb_store, "is_ready", None)
        if callable(is_ready_fn):
            try:
                return bool(is_ready_fn())
            except Exception:
                return False
    return True


def run_bad_case_replay(
    sqlite_store: YmsSqliteStore,
    duckdb_store: YmsDuckDBStore,
    settings: Settings | None = None,
    *,
    bad_cases: list[dict[str, Any]] | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Deterministically replay rejected bad cases against current ONNX, Fisher commonality, and pitfall RAG."""
    cfg = settings or get_settings()
    safe_limit = max(1, min(int(limit), 200))
    raw_cases = (
        bad_cases[:safe_limit]
        if bad_cases is not None
        else sqlite_store.list_rejected_bad_cases(limit=safe_limit)
    )
    cases = [bc for bc in raw_cases if isinstance(bc, dict)]

    clf, onnx_available = _load_onnx_classifier_safe(cfg)
    unique_wids = list(
        dict.fromkeys(str(bc.get("wafer_id") or "").strip() for bc in cases if str(bc.get("wafer_id") or "").strip())
    )
    has_lot_queries = any(
        (norm_lot := normalize_lot_id(bc.get("lot_id"))) and not is_custom_upload_lot(norm_lot)
        for bc in cases
    )
    will_query_duckdb = bool(unique_wids or has_lot_queries)
    duckdb_available = _probe_duckdb_available(duckdb_store, allow_connect_probe=not will_query_duckdb)
    lot_cache: dict[str, dict[str, Any]] = {}
    wafer_rec_cache: dict[str, dict[str, Any] | None] = {}
    wafer_pred_cache: dict[str, Any] = {}

    # Batch-fetch DuckDB wafer records in a single connection to eliminate N+1 connection churn
    if cases and duckdb_available:
        batch_getter = getattr(duckdb_store, "get_wafer_records_batch", None)
        if unique_wids and callable(batch_getter):
            try:
                batch_records = batch_getter(unique_wids)
                for wid in unique_wids:
                    wafer_rec_cache[wid] = batch_records.get(wid)
            except (FileNotFoundError, duckdb.Error, OSError):
                duckdb_available = False
                wafer_rec_cache.clear()
            except Exception:
                # Fall back to per-wafer lookup if batch read fails unexpectedly
                wafer_rec_cache.clear()

    # Pre-fetch SQLite verified cases & rejected bad cases ONCE instead of 2*N queries inside the loop,
    # sizing the pitfall pool dynamically so large replay batches (>30) never drop older pitfalls.
    pitfall_pool_limit = min(500, max(DEFAULT_PITFALL_POOL_LIMIT, safe_limit))
    prefetched_verified_cases: list[dict[str, Any]] = (
        sqlite_store.list_verified_cases(limit=DEFAULT_VERIFIED_CASE_POOL_LIMIT, status="active") if cases else []
    )
    prefetched_rejected_cases: list[dict[str, Any]] = (
        sqlite_store.list_rejected_bad_cases(limit=pitfall_pool_limit) if cases else []
    )

    items: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}
    replayed_with_duckdb = 0
    skipped_missing_wafer = 0
    truth_evaluated = 0
    onnx_truth_match = 0
    pattern_changed_count = 0
    pitfall_injected_count = 0
    composite_lot_cases = 0

    for bc in cases:
        aid = str(bc.get("analysis_id") or "")
        wafer_id = str(bc.get("wafer_id") or "").strip()
        lot_id = normalize_lot_id(bc.get("lot_id"))
        orig_pattern = str(bc.get("predicted_pattern") or bc.get("final_pattern") or "")
        orig_yield_pct = _safe_yield_pct(bc.get("yield_pct"))
        reason = str(bc.get("rejection_reason") or "未填写原因")
        note = str(bc.get("reviewer_note") or "")
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

        orig_step = str(bc.get("root_step") or "")
        orig_tool = str(bc.get("root_tool") or "")
        orig_chamber = str(bc.get("root_chamber") or "")
        orig_suspect = " / ".join(x for x in (orig_step, orig_tool, orig_chamber) if x) or None

        rec: dict[str, Any] | None = None
        if wafer_id and duckdb_available:
            if wafer_id in wafer_rec_cache:
                rec = wafer_rec_cache[wafer_id]
            else:
                try:
                    rec = duckdb_store.get_wafer_record(wafer_id)
                except (FileNotFoundError, duckdb.Error, OSError):
                    duckdb_available = False
                    rec = None
                except Exception:
                    rec = None
                wafer_rec_cache[wafer_id] = rec

        true_pattern: str | None = None
        replay_pattern: str | None = None
        replay_confidence: float | None = None
        needs_vlm_review: bool | None = None
        onnx_matches_truth: bool | None = None
        truth_is_composite = False
        pattern_changed = False
        replay_yield_pct = _safe_yield_pct(rec.get("yield_pct")) if rec is not None else None
        replayed_ok = False

        if rec is not None and clf is not None:
            if wafer_id in wafer_pred_cache:
                pred = wafer_pred_cache[wafer_id]
                replayed_ok = pred is not None
            else:
                raw_map = rec.get("wafer_map") or []
                try:
                    wm = np.asarray(raw_map, dtype=np.uint8)
                    pred = clf.predict(wm, settings=cfg)
                    replayed_ok = True
                except Exception:
                    replayed_ok = False
                    pred = None
                wafer_pred_cache[wafer_id] = pred

            if replayed_ok and pred is not None:
                replayed_with_duckdb += 1
                truth_components = _split_pattern_components(rec.get("true_pattern"))
                true_pattern = "+".join(truth_components) if truth_components else None
                replay_pattern = pred.top1_label
                replay_confidence = round(float(pred.top1_prob), 4)
                needs_vlm_review = bool(pred.needs_vlm_review)
                pattern_changed = _has_pattern_changed(replay_pattern, orig_pattern)
                if pattern_changed:
                    pattern_changed_count += 1
                onnx_matches_truth, truth_is_composite = _onnx_matches_ground_truth(replay_pattern, true_pattern)
                if onnx_matches_truth is not None:
                    truth_evaluated += 1
                    if onnx_matches_truth:
                        onnx_truth_match += 1

        if not replayed_ok:
            skipped_missing_wafer += 1

        replay_top_suspect: dict[str, Any] | None = None
        replay_significant_suspects: list[dict[str, Any]] = []
        composite_unmasked = False
        if lot_id and duckdb_available and not is_custom_upload_lot(lot_id):
            if lot_id not in lot_cache:
                try:
                    lot_cache[lot_id] = run_lot_commonality_analysis(duckdb_store, lot_id=lot_id, top_k=6)
                except (FileNotFoundError, duckdb.Error, OSError):
                    duckdb_available = False
                    lot_cache[lot_id] = {"suspects": [], "composite_unmasked": False}
                except Exception:
                    lot_cache[lot_id] = {"suspects": [], "composite_unmasked": False}
            lot_res = lot_cache[lot_id]
            composite_unmasked = bool(lot_res.get("composite_unmasked"))
            suspects = lot_res.get("suspects") or []
            if suspects:
                replay_top_suspect = _format_suspect_entry(suspects[0])
                replay_significant_suspects = [
                    _format_suspect_entry(s) for s in suspects if s.get("is_significant")
                ]
        if composite_unmasked or len(replay_significant_suspects) > 1:
            composite_lot_cases += 1

        # Build pitfall query strictly from pre-review observable signals (pattern + tool + chamber);
        # never leak post-hoc human rejection_reason or reviewer_note into replay retrieval.
        query_pattern = orig_pattern or (replay_pattern or "")
        query_tool = orig_tool or (
            str(replay_top_suspect.get("tool_id") or "").strip() if isinstance(replay_top_suspect, dict) else ""
        )
        query_chamber = orig_chamber or (
            str(replay_top_suspect.get("chamber_id") or "").strip() if isinstance(replay_top_suspect, dict) else ""
        )
        kb_query = " ".join(x for x in (query_pattern, query_tool, query_chamber) if x).strip()
        kb_hits = (
            search_knowledge_and_cases(
                query=kb_query,
                defect_type=query_pattern,
                sqlite_store=sqlite_store,
                top_k=3,
                include_pitfalls=True,
                verified_cases=prefetched_verified_cases,
                rejected_bad_cases=prefetched_rejected_cases,
            )
            if kb_query or query_pattern
            else []
        )
        pitfalls = [h for h in kb_hits if h.get("source") == "rejected_pitfall"]
        pitfall_ids = [str(p.get("evidence_id") or "") for p in pitfalls if p.get("evidence_id")]
        pitfall_injected = bool(pitfalls)
        if pitfall_injected:
            pitfall_injected_count += 1

        items.append(
            {
                "analysis_id": aid,
                "wafer_id": wafer_id,
                "lot_id": lot_id,
                "rejection_reason": reason,
                "reviewer_note": note,
                "original_pattern": orig_pattern,
                "original_yield_pct": orig_yield_pct,
                "original_suspect": orig_suspect,
                "duckdb_matched": rec is not None,
                "replay_yield_pct": replay_yield_pct,
                "true_pattern": true_pattern,
                "replay_pattern": replay_pattern,
                "replay_confidence": replay_confidence,
                "needs_vlm_review": needs_vlm_review,
                "onnx_matches_truth": onnx_matches_truth,
                "truth_is_composite": truth_is_composite,
                "pattern_changed": pattern_changed,
                "composite_unmasked": composite_unmasked,
                "replay_top_suspect": replay_top_suspect,
                "replay_significant_suspects": replay_significant_suspects,
                "pitfall_injected": pitfall_injected,
                "pitfall_evidence_ids": pitfall_ids,
                "reviewed_at": bc.get("reviewed_at"),
            }
        )

    total = len(cases)
    breakdown = [
        {"reason": k, "count": v}
        for k, v in sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {
        "total_bad_cases": total,
        "duckdb_available": duckdb_available,
        "onnx_available": onnx_available,
        "replayed_with_duckdb": replayed_with_duckdb,
        "skipped_missing_wafer": skipped_missing_wafer,
        "composite_lot_cases": composite_lot_cases,
        "truth_evaluated_count": truth_evaluated,
        "onnx_truth_match_count": onnx_truth_match,
        "onnx_truth_match_rate": round(onnx_truth_match / truth_evaluated, 4) if truth_evaluated > 0 else None,
        "pattern_changed_count": pattern_changed_count,
        "pitfall_injected_count": pitfall_injected_count,
        "pitfall_injection_rate": round(pitfall_injected_count / total, 4) if total > 0 else None,
        "rejection_breakdown": breakdown,
        "items": items,
    }
