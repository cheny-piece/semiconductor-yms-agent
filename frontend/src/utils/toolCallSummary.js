/**
 * Extract similar wafer match rows from a find_similar_wafers tool payload.
 * Supports canonical backend key (`matches`) as well as legacy `similar_wafers`.
 */
export function extractSimilarWaferMatches(result) {
  if (!result || typeof result !== "object") return [];
  const raw = Array.isArray(result.matches)
    ? result.matches
    : Array.isArray(result.similar_wafers)
    ? result.similar_wafers
    : [];
  return raw.filter((item) => item && typeof item === "object" && !Array.isArray(item));
}

/**
 * Format a concise, human-readable one-line summary for a YMS Agent tool call card.
 */
export function formatToolCallSummary(tc) {
  const tool = tc && typeof tc === "object" ? String(tc.tool || "") : "";
  const res = tc && typeof tc === "object" && tc.result && typeof tc.result === "object" ? tc.result : {};

  if (res.ok === false) {
    return `安全护栏拦截 / 报错：${res.error || "执行失败"}`;
  }
  if (tool === "run_readonly_sql") {
    const rows = Array.isArray(res.rows) ? res.rows : [];
    const rowCount = res.row_count ?? rows.length;
    const elapsedMs = res.elapsed_ms ?? 0;
    return `返回 ${rowCount} 行（${elapsedMs} ms）`;
  }
  if (tool === "query_fdc_equipment_health") {
    if (!res.connected) return res.message || res.error || "未接入 FDC 探针";
    if (res.status === "no_active_alarms") return res.message || "FDC 在线，当前腔室无活跃告警";
    const wid = res.fdc_wafer_id || "-";
    const hi = res.health_index ?? "--";
    const topVar = res.top_variable || "-";
    return `命中 FDC 晶圆 ${wid} · 健康度 ${hi} · Top ${topVar}`;
  }
  if (tool === "inspect_commonality_detail") {
    const stepId = res.step_id || "-";
    const toolId = res.tool_id || "-";
    const recCount = Array.isArray(res.recent_records) ? res.recent_records.length : 0;
    return `拉取 ${stepId}/${toolId} 近期 ${recCount} 条 PM 与良率记录`;
  }
  if (tool === "find_similar_wafers") {
    const matches = extractSimilarWaferMatches(res);
    if (matches.length === 0) {
      return "检索到 0 片历史相似晶圆";
    }
    const top = matches[0];
    const topWafer = typeof top.wafer_id === "string" && top.wafer_id.trim() ? top.wafer_id.trim() : "";
    const topPat =
      (typeof top.pattern === "string" && top.pattern.trim()) ||
      (typeof top.true_pattern === "string" && top.true_pattern.trim()) ||
      "";
    const topHint = topWafer && topPat ? `（Top: ${topWafer} / ${topPat}）` : topWafer ? `（Top: ${topWafer}）` : "";
    return `检索到 ${matches.length} 片历史相似晶圆${topHint}`;
  }
  if (tool === "search_yms_knowledge") {
    const docs = Array.isArray(res.documents)
      ? res.documents.filter((d) => d && typeof d === "object")
      : [];
    const titles = docs
      .map((d) => {
        const eid = d.evidence_id || "DOC";
        const label =
          (typeof d.defect_type === "string" && d.defect_type.trim()) ||
          (typeof d.title === "string" && d.title.trim()) ||
          "未分类";
        return `${eid}:${label}`;
      })
      .join("、");
    return `命中 ${docs.length} 条工艺机理/案例（${titles || "无"}）`;
  }
  return "执行成功";
}
