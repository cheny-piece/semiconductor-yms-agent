export const SUBSYSTEM_ZH = {
  vacuum_pressure: "真空压力子系统",
  bottom_rf: "底部射频子系统",
  top_rf: "顶部射频子系统",
  tcp_rf: "顶部射频子系统",
  gas_mfc: "气体流量子系统",
  helium_chuck: "氦气背冷卡盘",
  optical_oes: "光学终点/OES",
  rf_match: "射频匹配器",
  temperature: "腔室控温子系统",
};

export const SHAPE_ZH = {
  transient_spike: "瞬态尖峰",
  step_shift: "台阶突变",
  linear_ramp: "线性爬坡",
  normal_flat: "平稳正常",
  oscillation: "高频振荡",
};

export function formatSubsystem(key, fallback = "") {
  if (typeof key !== "string" || !key.trim()) return fallback;
  const trimmed = key.trim();
  return SUBSYSTEM_ZH[trimmed] || trimmed;
}

export function toFiniteNumber(value, fallback = null) {
  if (value === null || value === undefined || typeof value === "boolean") {
    return fallback;
  }
  if (typeof value === "string" && value.trim() === "") {
    return fallback;
  }
  const num = Number(value);
  return Number.isFinite(num) ? num : fallback;
}

export function formatFiniteNumber(value, digits = 2, fallback = "--") {
  const num = toFiniteNumber(value, null);
  if (num === null) return fallback;
  const clean = Object.is(num, -0) || Math.abs(num) < 1e-12 ? 0 : num;
  return clean.toFixed(digits);
}

export function formatZScore(value, digits = 2, fallback = "--") {
  const formatted = formatFiniteNumber(value, digits, null);
  return formatted === null ? fallback : `${formatted}σ`;
}

export function computeZBarPercent(value, scaleMax = 6, minPct = 6) {
  const num = toFiniteNumber(value, null);
  if (num === null || !Number.isFinite(scaleMax) || scaleMax <= 0) {
    return 0;
  }
  const absVal = Math.abs(num);
  const pct = Math.min(100, Math.round((absVal / scaleMax) * 100));
  return Math.max(pct, minPct);
}

export function clampPercent(value, fallback = 0) {
  const num = toFiniteNumber(value, null);
  if (num === null) return fallback;
  return Math.max(0, Math.min(100, num));
}

export function resolveFdcPresetMode(settings) {
  const z = toFiniteNumber(settings?.z_threshold, null);
  if (z === null) return "unknown";
  if (z >= 6.2) return "conservative";
  if (z <= 5.8) return "balanced";
  return "custom";
}

function readCleanString(val) {
  if (typeof val !== "string") return "";
  return val.trim();
}

export function formatDiagnosisItem(item, fallback = "（无详细说明）") {
  if (typeof item === "string") {
    const trimmed = item.trim();
    return trimmed || fallback;
  }
  if (!item || typeof item !== "object" || Array.isArray(item)) {
    return fallback;
  }
  const primaryKeys = [
    "text",
    "action",
    "step",
    "description",
    "summary",
    "detail",
    "recommendation",
    "message",
    "reason",
  ];
  const title = readCleanString(item.title || item.name || item.variable || item.subsystem);
  let body = "";
  for (const key of primaryKeys) {
    const candidate = readCleanString(item[key]);
    if (candidate) {
      body = candidate;
      break;
    }
  }
  if (title && body && title !== body) {
    return `${title}：${body}`;
  }
  return body || title || fallback;
}

export function formatDiagnosisFallbackSummary(diag) {
  const fallback = "已完成 FDC 诊断分析，暂无结构化摘要文本，请展开下方工具轨迹查看详情。";
  if (typeof diag === "string") {
    const trimmed = diag.trim();
    if (!trimmed || (trimmed.startsWith("{") && trimmed.endsWith("}"))) {
      return fallback;
    }
    return trimmed;
  }
  if (!diag || typeof diag !== "object" || Array.isArray(diag)) {
    return fallback;
  }
  for (const key of ["summary", "root_cause_summary", "conclusion", "executive_summary", "message", "detail"]) {
    const candidate = readCleanString(diag[key]);
    if (candidate) return candidate;
  }
  return fallback;
}

export function hasStructuredDiagnosisContent(diag) {
  if (!diag || typeof diag !== "object" || Array.isArray(diag)) {
    return false;
  }
  return (
    (Array.isArray(diag.observations) && diag.observations.length > 0) ||
    (Array.isArray(diag.possible_causes) && diag.possible_causes.length > 0) ||
    (Array.isArray(diag.recommended_checks) && diag.recommended_checks.length > 0)
  );
}

export function resolveRecommendedActions(diag) {
  if (!diag || typeof diag !== "object" || Array.isArray(diag)) {
    return [];
  }
  if (Array.isArray(diag.recommended_actions) && diag.recommended_actions.length > 0) {
    return diag.recommended_actions;
  }
  if (Array.isArray(diag.actions) && diag.actions.length > 0) {
    return diag.actions;
  }
  return [];
}
