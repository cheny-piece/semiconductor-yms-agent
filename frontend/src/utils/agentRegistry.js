const SAFE_HTTP_URL_RE = /^https?:\/\/[^\s"'<>]+$/i;

export function sanitizeExternalUrl(rawUrl) {
  if (typeof rawUrl !== "string") return "";
  const trimmed = rawUrl.trim();
  if (!trimmed || !SAFE_HTTP_URL_RE.test(trimmed)) return "";
  return trimmed;
}

export function resolveAgentAction(agent) {
  if (!agent || typeof agent !== "object") {
    return { kind: "pluggable", label: "按 AgentCard 契约即插即用" };
  }
  const id = String(agent.id || "").trim();
  const status = String(agent.live_status || "").trim();

  if (id === "yms-agent") {
    return { kind: "internal", view: "yms", label: "进入 YMS 工作台" };
  }
  if (id === "fdc-agent") {
    return { kind: "internal", view: "fdc", label: "进入 FDC 波形工作台" };
  }
  if (status === "pluggable" || agent.kind === "pluggable_slot") {
    return { kind: "pluggable", label: "按 AgentCard 契约即插即用" };
  }

  const candidateUrl =
    sanitizeExternalUrl(agent.ui_url) ||
    sanitizeExternalUrl(agent.public_url) ||
    sanitizeExternalUrl(agent.endpoints?.ui) ||
    sanitizeExternalUrl(agent.default_base_url);

  if (candidateUrl && (status === "online" || status === "degraded")) {
    return {
      kind: "external",
      href: candidateUrl,
      label: status === "degraded" ? "访问外部工作台 (降级)" : "打开扩展工作台",
    };
  }
  if (status === "offline") {
    return { kind: "status", label: "外部服务离线 · 暂不可访问" };
  }
  return { kind: "status", label: "已注册外部 Agent（未配置前端入口）" };
}
