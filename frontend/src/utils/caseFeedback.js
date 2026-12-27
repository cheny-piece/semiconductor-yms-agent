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
