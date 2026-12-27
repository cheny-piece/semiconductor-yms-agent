import React, { useEffect, useRef, useState } from "react";
import { Activity, AlertTriangle, BookOpen, ExternalLink, Layers, Link2, Waves, X } from "lucide-react";
import { readHttpError } from "../utils/httpError.js";
import { sanitizeWaveformPoints } from "../utils/waveformSanitize.js";
import {
  SUBSYSTEM_ZH,
  SHAPE_ZH,
  formatFiniteNumber,
  formatZScore,
  normalizeFdcRelatedCases,
} from "../utils/fdcFormat.js";
import { FOCUSABLE_SELECTOR, getNextFocusTrapIndex } from "../utils/focusTrap.js";

function MiniSparkline({ name, points }) {
  const sanitized = sanitizeWaveformPoints(points);
  if (!sanitized) return null;
  const { points: sorted, minY, maxY, spanY } = sanitized;
  const W = 380;
  const H = 82;
  const pad = { l: 8, r: 8, t: 8, b: 8 };
  const sx = (i) => pad.l + (i / (sorted.length - 1)) * (W - pad.l - pad.r);
  const sy = (v) => pad.t + ((maxY - v) / spanY) * (H - pad.t - pad.b);
  const upper = sorted.map((p, i) => `${sx(i).toFixed(1)},${sy(p.ref + 2 * p.ref_std).toFixed(1)}`);
  const lower = [...sorted]
    .reverse()
    .map((p, ri) => `${sx(sorted.length - 1 - ri).toFixed(1)},${sy(p.ref - 2 * p.ref_std).toFixed(1)}`);
  const bandPath = `M ${upper.join(" L ")} L ${lower.join(" L ")} Z`;
  const refPath = sorted.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(i).toFixed(1)},${sy(p.ref).toFixed(1)}`).join(" ");
  const valPath = sorted.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(i).toFixed(1)},${sy(p.value).toFixed(1)}`).join(" ");

  return (
    <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
      <div className="flex flex-wrap items-center justify-between gap-1 text-[11px] mb-1">
        <span className="font-mono font-bold text-slate-800 dark:text-slate-100 break-all">{name}</span>
        <span className="text-slate-600 dark:text-slate-400">红=异常 · 绿带=±2σ基线</span>
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`${name} 传感器异常波形与 ±2σ 基线`}
        className="w-full h-20"
      >
        <path d={bandPath} fill="rgba(16,185,129,0.18)" />
        <path d={refPath} fill="none" stroke="#10b981" strokeWidth="1.2" strokeDasharray="3 2" />
        <path d={valPath} fill="none" stroke="#ef4444" strokeWidth="1.8" />
      </svg>
    </div>
  );
}

export default function FdcDrawer({ target, onClose, onOpenFullFdc }) {
  const [loading, setLoading] = useState(false);
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [retryTick, setRetryTick] = useState(0);
  const dialogRef = useRef(null);
  const closeBtnRef = useRef(null);
  const previousFocusRef = useRef(null);
  const skipRestoreFocusRef = useRef(false);
  const isOpen = Boolean(target);

  useEffect(() => {
    if (!isOpen) return undefined;
    previousFocusRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const focusTimer = window.setTimeout(() => {
      if (closeBtnRef.current && typeof closeBtnRef.current.focus === "function") {
        closeBtnRef.current.focus({ preventScroll: true });
      } else if (dialogRef.current && typeof dialogRef.current.focus === "function") {
        dialogRef.current.focus({ preventScroll: true });
      }
    }, 0);
    return () => {
      window.clearTimeout(focusTimer);
      const prevEl = previousFocusRef.current;
      previousFocusRef.current = null;
      if (
        !skipRestoreFocusRef.current &&
        prevEl &&
        prevEl.isConnected &&
        prevEl.getClientRects().length > 0 &&
        typeof prevEl.focus === "function"
      ) {
        prevEl.focus({ preventScroll: true });
      }
      skipRestoreFocusRef.current = false;
    };
  }, [isOpen]);

  useEffect(() => {
    if (!isOpen) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape" && !e.isComposing) {
        e.preventDefault();
        onClose();
        return;
      }
      const container = dialogRef.current;
      if (e.key === "Tab" && container) {
        const focusables = Array.from(container.querySelectorAll(FOCUSABLE_SELECTOR)).filter(
          (el) => el instanceof HTMLElement && el.getClientRects().length > 0
        );
        const activeIdx = focusables.indexOf(document.activeElement);
        const step = getNextFocusTrapIndex(focusables.length, activeIdx, e.shiftKey);
        if (step.action === "focus_container") {
          e.preventDefault();
          container.focus({ preventScroll: true });
        } else if (step.action === "focus_index") {
          e.preventDefault();
          focusables[step.index]?.focus();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isOpen, onClose]);

  useEffect(() => {
    if (!target) return;
    const controller = new AbortController();
    setLoading(true);
    setErr("");
    setData(null);
    const params = new URLSearchParams({
      step_id: target.step_id || "",
      tool_id: target.tool_id || "",
      chamber_id: target.chamber_id || "",
    });
    fetch(`/api/hub/fdc/diagnostics?${params.toString()}`, { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok) {
          throw new Error(await readHttpError(r));
        }
        return r.json();
      })
      .then((d) => {
        if (!controller.signal.aborted) setData(d);
      })
      .catch((e) => {
        if (e.name !== "AbortError") setErr(String(e.message || e));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [target, retryTick]);

  if (!target) return null;

  const relatedCases = normalizeFdcRelatedCases(data?.related_cases, 3);
  const fdcWaferId = typeof data?.fdc_wafer_id === "string" ? data.fdc_wafer_id.trim() : "";
  const canOpenWithWafer = Boolean(
    !loading && !err && data?.connected && data?.status !== "no_active_alarms" && fdcWaferId
  );
  const openFullFdcDisabledReason = loading
    ? "正在拉取关联 FDC 晶圆信息"
    : err
    ? "FDC 诊断查询失败，暂无可带入的关联晶圆"
    : !data?.connected
    ? data?.status === "not_connected"
      ? "该工序尚未接入 FDC 探针，暂无关联晶圆"
      : "FDC 服务当前不可达，暂无关联晶圆"
    : data?.status === "no_active_alarms"
    ? "当前腔室无活跃告警，暂无关联异常晶圆"
    : "当前诊断记录未返回关联 FDC 晶圆编号";

  return (
    <div className="fixed inset-0 z-40 flex justify-end bg-slate-950/40 backdrop-blur-[1px]" onClick={onClose}>
      <div
        ref={dialogRef}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby="fdc-drawer-title"
        className="w-full max-w-lg bg-white dark:bg-slate-900 border-l border-slate-200 dark:border-slate-800 h-full flex flex-col shadow-2xl focus:outline-none"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-4 sm:px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div
              id="fdc-drawer-title"
              className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-slate-100"
            >
              <Link2 className="w-4 h-4 text-indigo-600 dark:text-indigo-400 shrink-0" />
              <span className="truncate">FDC 跨服务机台波形与因果证据</span>
            </div>
            <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5 font-mono truncate">
              {target.step_id} / {target.tool_id} / {target.chamber_id || "-"}
            </p>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={onClose}
            aria-label="关闭 FDC 抽屉"
            className="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300 shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 sm:p-5 space-y-4 text-xs">
          {loading && (
            <div className="p-6 text-center text-slate-600 dark:text-slate-400 animate-pulse">
              正在实时调用 FDC 服务（:8001）拉取传感器波形与因果拓扑...
            </div>
          )}

          {err && (
            <div
              role="alert"
              aria-live="assertive"
              className="p-3 rounded-lg bg-red-50 dark:bg-red-950/50 border border-red-300 dark:border-red-500/40 text-red-700 dark:text-red-200 flex flex-wrap items-center justify-between gap-2"
            >
              <span className="min-w-0 break-words">查询失败：{err}</span>
              <button
                type="button"
                disabled={loading}
                onClick={() => setRetryTick((t) => t + 1)}
                className="px-2.5 py-1 rounded-lg bg-white dark:bg-slate-900 border border-red-300 dark:border-red-700 text-[11px] font-medium hover:bg-red-100 dark:hover:bg-red-900/40 disabled:opacity-50 disabled:cursor-not-allowed shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              >
                重新查询
              </button>
            </div>
          )}

          {data && !data.connected && (
            <div className="p-4 rounded-xl bg-amber-50 dark:bg-amber-950/30 border border-amber-300 dark:border-amber-500/40 text-amber-900 dark:text-amber-200 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="font-semibold flex items-center gap-1.5">
                  <AlertTriangle className="w-4 h-4" />
                  {data.status === "not_connected" ? "该工序暂未接入 FDC 探针（可插拔扩展）" : "FDC 服务当前不可达"}
                </div>
                {data.status !== "not_connected" && (
                  <button
                    type="button"
                    disabled={loading}
                    onClick={() => setRetryTick((t) => t + 1)}
                    className="px-2.5 py-1 rounded-lg bg-white dark:bg-slate-900 border border-amber-300 dark:border-amber-700 text-[11px] font-medium hover:bg-amber-100 dark:hover:bg-amber-900/40 disabled:opacity-50 disabled:cursor-not-allowed shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                  >
                    重新查询
                  </button>
                )}
              </div>
              <p className="leading-relaxed opacity-90">{data.message}</p>
            </div>
          )}

          {data && data.connected && data.status === "no_active_alarms" && (
            <div className="p-4 rounded-xl bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-300 dark:border-emerald-500/40 text-emerald-900 dark:text-emerald-200 space-y-2">
              <div className="font-semibold flex items-center gap-1.5">
                <Activity className="w-4 h-4" />
                FDC 实时探针在线 · 当前腔室无活跃告警
              </div>
              <p className="leading-relaxed opacity-90">{data.message}</p>
            </div>
          )}

          {data && data.connected && data.status !== "no_active_alarms" && (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">关联 FDC 晶圆</div>
                  <div className="text-sm font-bold font-mono text-indigo-700 dark:text-indigo-300 mt-0.5">
                    {data.fdc_wafer_id || "-"}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">机台健康指数</div>
                  <div className="text-sm font-bold text-red-600 dark:text-red-400 mt-0.5">
                    {formatFiniteNumber(data.health_index, 1)}
                  </div>
                </div>
                <div className="col-span-2 sm:col-span-1 p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">跨服务延迟</div>
                  <div className="text-sm font-bold text-emerald-600 dark:text-emerald-400 mt-0.5">
                    {data.latency_ms != null ? `${data.latency_ms} ms` : "--"}
                  </div>
                </div>
              </div>

              <div className="p-3.5 rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-slate-800 dark:text-slate-200 flex items-center gap-1.5">
                    <Activity className="w-3.5 h-3.5 text-red-500 shrink-0" />
                    设备型号与首要异常子系统
                  </span>
                  <span className="px-2 py-0.5 rounded bg-red-100 text-red-800 dark:bg-red-500/20 dark:text-red-300 font-medium shrink-0">
                    {SUBSYSTEM_ZH[data.primary_subsystem] || data.primary_subsystem || "刻蚀子系统"}
                  </span>
                </div>
                <div className="text-slate-600 dark:text-slate-400 break-words leading-relaxed">
                  {data.machine_model} · Top 异常通道：
                  <span className="font-mono font-semibold text-slate-900 dark:text-slate-100 ml-1">
                    {data.top_variable || "-"}
                  </span>
                  {data.pca?.t2 != null && (
                    <span className="ml-2 inline-block font-mono text-[11px] text-indigo-600 dark:text-indigo-300">
                      (PCA T²={formatFiniteNumber(data.pca.t2, 1)} / SPE={formatFiniteNumber(data.pca.spe, 1)})
                    </span>
                  )}
                </div>
              </div>

              {(data.sparklines || []).length > 0 && (
                <div className="space-y-2">
                  <div className="font-semibold text-slate-700 dark:text-slate-300 flex items-center gap-1.5">
                    <Waves className="w-3.5 h-3.5 text-indigo-500" />
                    关键异常传感器波形速览（±2σ）
                  </div>
                  {data.sparklines.map((sp) => (
                    <MiniSparkline key={sp.name} name={sp.name} points={sp.points} />
                  ))}
                </div>
              )}

              {(data.root_cause_sensors || []).length > 0 && (
                <div>
                  <div className="font-semibold text-slate-700 dark:text-slate-300 mb-2 flex items-center gap-1.5">
                    <Layers className="w-3.5 h-3.5 text-amber-500" />
                    上游因果根因传感器（FDC 拓扑剪枝）
                  </div>
                  <div className="space-y-1.5">
                    {data.root_cause_sensors.map((s, i) => (
                      <div key={i} className="p-2.5 rounded-lg bg-red-50/70 dark:bg-red-950/20 border border-red-200 dark:border-red-500/30 flex flex-wrap items-center justify-between gap-2">
                        <div className="min-w-0 flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                          <span className="font-mono font-bold text-red-800 dark:text-red-300 break-all">{s.variable}</span>
                          {s.subsystem && (
                            <span className="text-slate-600 dark:text-slate-300">{SUBSYSTEM_ZH[s.subsystem] || s.subsystem}</span>
                          )}
                        </div>
                        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] shrink-0">
                          {(s.shape_label || s.shape) && (
                            <span className="px-1.5 py-0.5 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200">
                              {s.shape_label || SHAPE_ZH[s.shape] || s.shape}
                            </span>
                          )}
                          {s.max_z != null && (
                            <span className="text-red-700 dark:text-red-300 font-semibold">
                              Z={formatZScore(s.max_z, 1)}
                            </span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {(data.downstream_sensors || []).length > 0 && (
                <div>
                  <div className="font-semibold text-slate-700 dark:text-slate-300 mb-1.5">下游伴随异常传感器</div>
                  <div className="flex flex-wrap gap-1.5">
                    {data.downstream_sensors.map((s, i) => (
                      <span key={i} className="px-2 py-1 rounded bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 font-mono text-[11px]">
                        {s.variable} {s.max_z != null ? `(${formatZScore(s.max_z, 1)})` : ""}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {relatedCases.length > 0 && (
                <div>
                  <div className="font-semibold text-slate-700 dark:text-slate-300 mb-2 flex items-center gap-1.5">
                    <BookOpen className="w-3.5 h-3.5 text-indigo-500" />
                    关联 FDC 历史排障案例（FDC-01 召回 · {relatedCases.length} 条）
                  </div>
                  <div className="space-y-2">
                    {relatedCases.map((c) => (
                      <div
                        key={c.id}
                        className="p-2.5 rounded-lg bg-indigo-50/60 dark:bg-indigo-950/25 border border-indigo-200 dark:border-indigo-500/30 space-y-1.5"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-1.5">
                          <span className="min-w-0 break-words font-semibold text-slate-900 dark:text-slate-100 leading-snug">
                            {c.title}
                          </span>
                          <div className="flex flex-wrap items-center gap-1 shrink-0">
                            <span className="px-1.5 py-0.5 rounded bg-white dark:bg-slate-900 border border-indigo-200 dark:border-indigo-500/40 font-mono text-[10px] text-indigo-700 dark:text-indigo-300">
                              {c.id}
                            </span>
                            {c.subsystemLabel && (
                              <span className="px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-200 text-[10px] font-medium">
                                {c.subsystemLabel}
                              </span>
                            )}
                            {c.scoreLabel && (
                              <span className="text-[10px] font-mono text-emerald-700 dark:text-emerald-300">
                                {c.scoreLabel}
                              </span>
                            )}
                          </div>
                        </div>
                        {c.summary && (
                          <p className="text-[11px] leading-relaxed text-slate-700 dark:text-slate-300 break-words">
                            {c.summary}
                          </p>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>

        <div className="px-4 sm:px-5 py-3 border-t border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2 bg-slate-50 dark:bg-slate-950">
          <span className="text-[11px] text-slate-600 dark:text-slate-400">证据契约：FDC-01 · 按 Esc 关闭</span>
          <button
            type="button"
            disabled={!canOpenWithWafer}
            title={canOpenWithWafer ? `带 ${fdcWaferId} 切入完整 FDC 工作台` : openFullFdcDisabledReason}
            onClick={() => {
              if (!canOpenWithWafer) return;
              skipRestoreFocusRef.current = true;
              onClose();
              onOpenFullFdc(fdcWaferId);
            }}
            className="max-w-full px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            <ExternalLink className="w-3.5 h-3.5 shrink-0" />
            <span className="break-words text-left">
              {canOpenWithWafer
                ? `带 ${fdcWaferId} 切入完整 FDC 工作台`
                : loading
                ? "正在匹配关联 FDC 晶圆..."
                : "当前无关联 FDC 晶圆"}
            </span>
          </button>
        </div>
      </div>
    </div>
  );
}
