/**
 * Resolve linked Case Memory status and construct accurate cross-view workbench
 * feedback so revoked cases are never misrepresented as active cases.
 */

export function resolveLinkedCaseStatus(caseId, casesList) {
  const cleanId = typeof caseId === "string" ? caseId.trim() : "";
  if (!cleanId || !Array.isArray(casesList) || casesList.length === 0) {
    return "unknown";
  }
  const matched = casesList.find((c) => c && typeof c === "object" && c.case_id === cleanId);
  if (!matched) {
    return "unknown";
  }
  const rawStatus = typeof matched.status === "string" ? matched.status.trim().toLowerCase() : "";
  return rawStatus === "revoked" ? "revoked" : "active";
}

export function buildReplayReviewFeedback(rec, casesList) {
  if (!rec || typeof rec !== "object") {
    return null;
  }
  const status = typeof rec.status === "string" ? rec.status.trim() : "";
  const linkedCaseId = typeof rec.linked_case_id === "string" ? rec.linked_case_id.trim() : "";
  if (status === "confirmed" && linkedCaseId) {
    const caseStatus = resolveLinkedCaseStatus(linkedCaseId, casesList);
    if (caseStatus === "revoked") {
      return {
        text: `该历史分析关联案例 ${linkedCaseId} 当前已作废下线（可在案例库查看或恢复生效）。`,
        caseId: linkedCaseId,
        isRejected: true,
        isRevokedCase: true,
      };
    }
    return {
      text: `该历史分析已确认并关联生效案例 ${linkedCaseId}。`,
      caseId: linkedCaseId,
      isRejected: false,
      isRevokedCase: false,
    };
  }
  if (status === "rejected") {
    return {
      text: `该历史分析已驳回标注（原因：${rec.rejection_reason || "未填写原因"}）。`,
      caseId: null,
      isRejected: true,
      isRevokedCase: false,
    };
  }
  return null;
}

export function buildCaseGovernanceSyncFeedback(caseId, nextStatus) {
  const cleanId = typeof caseId === "string" ? caseId.trim() : "";
  if (!cleanId) return null;
  if (nextStatus === "revoked") {
    return {
      text: `关联案例 ${cleanId} 已在案例库作废下线，不再参与 Agent 召回（可前往案例库恢复生效）。`,
      caseId: cleanId,
      isRejected: true,
      isRevokedCase: true,
    };
  }
  if (nextStatus === "active") {
    return {
      text: `关联案例 ${cleanId} 已在案例库恢复生效，已重新纳入 Case Memory 召回索引。`,
      caseId: cleanId,
      isRejected: false,
      isRevokedCase: false,
    };
  }
  return null;
}

/**
 * Build semantically accurate FDC workbench review banner feedback so rejected
 * diagnoses display amber warning cues instead of contradictory green text.
 */
export function buildFdcReviewFeedback(decision, promotedCaseId = "") {
  const cleanDecision = typeof decision === "string" ? decision.trim() : "";
  if (cleanDecision === "confirmed") {
    return {
      text: "已提交 EE 确认复核",
      isError: false,
      isRejected: false,
    };
  }
  if (cleanDecision === "rejected") {
    const cleanPromoted = typeof promotedCaseId === "string" ? promotedCaseId.trim() : "";
    return {
      text: cleanPromoted
        ? `已提交驳回标注（注意：此前已沉淀案例 ${cleanPromoted}，如需移出索引请前往 FDC 案例库作废下线）`
        : "已提交驳回标注（已锁定「沉淀案例」，防止误写入 FDC Case Memory）",
      isError: false,
      isRejected: true,
    };
  }
  return null;
}

/**
 * Merge an FDC CSV upload "detect" SSE event into left-panel detail without
 * leaking metrics/waveforms from a previously viewed catalog wafer when no
 * local CSV preview was generated.
 */
export function mergeFdcUploadDetectDetail(prevDetail, detectEvt, filename = "") {
  const evt = detectEvt && typeof detectEvt === "object" ? detectEvt : {};
  const uploadedId = typeof evt.wafer_id === "string" ? evt.wafer_id.trim() : "";
  const cleanFile = typeof filename === "string" ? filename.trim() : "";
  const fallbackId = uploadedId || (cleanFile ? `upload:${cleanFile}` : "upload:csv");
  const keepPrev = Boolean(
    prevDetail &&
      typeof prevDetail === "object" &&
      (prevDetail.is_local_preview || (uploadedId && prevDetail.wafer_id === uploadedId))
  );
  const base = keepPrev ? prevDetail : { is_local_preview: false };
  return {
    ...base,
    wafer_id: fallbackId,
    detection: {
      ...(keepPrev && prevDetail?.detection && typeof prevDetail.detection === "object"
        ? prevDetail.detection
        : {}),
      health_index: evt.health_index,
      max_abs_z: evt.max_abs_z,
      is_anomaly: evt.is_anomaly,
    },
  };
}
