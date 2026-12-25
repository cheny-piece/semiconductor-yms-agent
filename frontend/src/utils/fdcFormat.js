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
