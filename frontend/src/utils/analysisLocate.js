/**
 * Normalize a full GET /api/yms/analyses/{id} record into the summary shape
 * rendered by the HITL audit queue, enabling cross-panel location of older
 * analyses beyond the default top-20 list.
 */
export function normalizeAnalysisRecord(rec, linkedCaseId = null) {
  if (!rec || typeof rec !== "object" || !rec.analysis_id) return null;
  const rep = rec.report && typeof rec.report === "object" ? rec.report : {};
  const hyps = Array.isArray(rep.root_cause_hypotheses) ? rep.root_cause_hypotheses : [];
  const topH = hyps[0] && typeof hyps[0] === "object" ? hyps[0] : {};
  const eightD = rep.eight_d_draft && typeof rep.eight_d_draft === "object" ? rep.eight_d_draft : {};
  const rawD5 = eightD.d5_corrective_actions;
  const d5Actions = Array.isArray(rawD5) ? rawD5 : rawD5 ? [String(rawD5)] : [];
  const cited = Array.isArray(rep.cited_evidence_ids) ? rep.cited_evidence_ids : [];

  return {
    analysis_id: rec.analysis_id,
    wafer_id: rec.wafer_id || "",
    lot_id: rec.lot_id || "",
    vision_route: rec.vision_route || "",
    final_pattern: rec.final_pattern || "",
    yield_pct: rec.yield_pct ?? null,
    status: rec.status || "pending_review",
    rejection_reason: rec.rejection_reason ?? null,
    reviewer_note: rec.reviewer_note ?? null,
    created_at: rec.created_at || "",
    linked_case_id: rec.linked_case_id ?? linkedCaseId ?? null,
    executive_summary: rec.executive_summary ?? String(rep.executive_summary || ""),
    root_step: rec.root_step ?? String(topH.step_id || rep.suspect_step || ""),
    root_tool: rec.root_tool ?? String(topH.tool_id || rep.suspect_tool || ""),
    root_chamber: rec.root_chamber ?? String(topH.chamber_id || rep.suspect_chamber || ""),
    d5_actions: Array.isArray(rec.d5_actions) ? rec.d5_actions : d5Actions,
    cited_evidence_ids: Array.isArray(rec.cited_evidence_ids) ? rec.cited_evidence_ids : cited,
  };
}

/**
 * Build a stable deduplication key for a one-shot focusCaseTarget payload.
 */
export function buildFocusCaseKey(target) {
  if (!target || typeof target !== "object") return null;
  const rawId = typeof target.caseId === "string" ? target.caseId.trim() : "";
  if (!rawId) return null;
  const seq = target.seq;
  if (seq !== undefined && seq !== null && String(seq).trim() !== "") {
    return `${rawId}::${String(seq).trim()}`;
  }
  return rawId;
}

/**
 * Decide whether YmsCaseKnowledgeView should consume focusCaseTarget.
 * Prevents Keep-Alive tab re-entry (active: false -> true) from re-running
 * locateCase on a previously consumed target and wiping filter/scroll state.
 */
export function shouldConsumeFocusCaseTarget(active, target, lastConsumedKey) {
  if (!active) {
    return { shouldConsume: false, key: null };
  }
  const key = buildFocusCaseKey(target);
  if (!key || key === lastConsumedKey) {
    return { shouldConsume: false, key };
  }
  return { shouldConsume: true, key };
}
