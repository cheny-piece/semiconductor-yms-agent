from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from app.agent.knowledge import search_knowledge_and_cases
from app.analytics.commonality import run_lot_commonality_analysis
from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import Settings, get_settings
from app.db.sqlite_store import YmsSqliteStore
from app.vision.onnx_infer import WaferOnnxClassifier


def load_bad_cases_jsonl(jsonl_path: Path, limit: int = 200) -> list[dict[str, Any]]:
    """Load structured bad-case records from an exported JSONL file."""
    safe_limit = max(1, min(int(limit), 500))
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Bad-case JSONL file not found: {jsonl_path}")

    items: list[dict[str, Any]] = []
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            continue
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
    cases = (
        bad_cases[:safe_limit]
        if bad_cases is not None
        else sqlite_store.list_rejected_bad_cases(limit=safe_limit)
    )

    clf = WaferOnnxClassifier.get_instance(cfg) if cases else None
    lot_cache: dict[str, dict[str, Any]] = {}

    items: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}
    replayed_with_duckdb = 0
    skipped_missing_wafer = 0
    truth_evaluated = 0
    onnx_truth_match = 0
    pattern_changed_count = 0
    pitfall_injected_count = 0

    for bc in cases:
        aid = str(bc.get("analysis_id") or "")
        wafer_id = str(bc.get("wafer_id") or "")
        lot_id = str(bc.get("lot_id") or "")
        orig_pattern = str(bc.get("predicted_pattern") or bc.get("final_pattern") or "")
        reason = str(bc.get("rejection_reason") or "未填写原因")
        note = str(bc.get("reviewer_note") or "")
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

        orig_step = str(bc.get("root_step") or "")
        orig_tool = str(bc.get("root_tool") or "")
        orig_chamber = str(bc.get("root_chamber") or "")
        orig_suspect = " / ".join(x for x in (orig_step, orig_tool, orig_chamber) if x) or None

        rec = duckdb_store.get_wafer_record(wafer_id) if wafer_id else None
        true_pattern: str | None = None
        replay_pattern: str | None = None
        replay_confidence: float | None = None
        needs_vlm_review: bool | None = None
        onnx_matches_truth: bool | None = None
        pattern_changed = False

        if rec is not None and clf is not None:
            replayed_with_duckdb += 1
            wm = np.asarray(rec["wafer_map"], dtype=np.uint8)
            pred = clf.predict(wm, settings=cfg)
            true_pattern = str(rec.get("true_pattern") or "") or None
            replay_pattern = pred.top1_label
            replay_confidence = round(float(pred.top1_prob), 4)
            needs_vlm_review = bool(pred.needs_vlm_review)
            pattern_changed = bool(orig_pattern and replay_pattern != orig_pattern)
            if pattern_changed:
                pattern_changed_count += 1
            if true_pattern is not None:
                truth_evaluated += 1
                onnx_matches_truth = replay_pattern == true_pattern
                if onnx_matches_truth:
                    onnx_truth_match += 1
        else:
            skipped_missing_wafer += 1

        replay_top_suspect: dict[str, Any] | None = None
        if lot_id and lot_id != "CUSTOM_UPLOAD":
            if lot_id not in lot_cache:
                try:
                    lot_cache[lot_id] = run_lot_commonality_analysis(duckdb_store, lot_id=lot_id, top_k=3)
                except Exception:
                    lot_cache[lot_id] = {"suspects": []}
            suspects = lot_cache[lot_id].get("suspects") or []
            if suspects:
                s0 = suspects[0]
                replay_top_suspect = {
                    "step_id": s0.get("step_id"),
                    "tool_id": s0.get("tool_id"),
                    "chamber_id": s0.get("chamber_id"),
                    "p_value": s0.get("p_value"),
                    "p_value_fdr": s0.get("p_value_fdr"),
                    "is_significant": bool(s0.get("is_significant")),
                }

        kb_query = " ".join(x for x in (orig_pattern, orig_tool, orig_chamber, reason) if x).strip()
        kb_hits = (
            search_knowledge_and_cases(
                query=kb_query or "Edge-Ring",
                defect_type=orig_pattern,
                sqlite_store=sqlite_store,
                top_k=3,
                include_pitfalls=True,
            )
            if kb_query or orig_pattern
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
                "original_suspect": orig_suspect,
                "duckdb_matched": rec is not None,
                "true_pattern": true_pattern,
                "replay_pattern": replay_pattern,
                "replay_confidence": replay_confidence,
                "needs_vlm_review": needs_vlm_review,
                "onnx_matches_truth": onnx_matches_truth,
                "pattern_changed": pattern_changed,
                "replay_top_suspect": replay_top_suspect,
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
        "replayed_with_duckdb": replayed_with_duckdb,
        "skipped_missing_wafer": skipped_missing_wafer,
        "truth_evaluated_count": truth_evaluated,
        "onnx_truth_match_count": onnx_truth_match,
        "onnx_truth_match_rate": round(onnx_truth_match / truth_evaluated, 4) if truth_evaluated > 0 else None,
        "pattern_changed_count": pattern_changed_count,
        "pitfall_injected_count": pitfall_injected_count,
        "pitfall_injection_rate": round(pitfall_injected_count / total, 4) if total > 0 else None,
        "rejection_breakdown": breakdown,
        "items": items,
    }
