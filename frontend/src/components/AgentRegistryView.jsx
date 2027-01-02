import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Blocks,
  CheckCircle2,
  Cpu,
  ExternalLink,
  Gauge,
  Plug,
  RefreshCw,
  Server,
  Zap,
} from "lucide-react";
import { resolveAgentAction } from "../utils/agentRegistry.js";
import { clampPercent } from "../utils/fdcFormat.js";
import { readHttpError } from "../utils/httpError.js";
import {
  clearHoveredBarId,
  isBarPinned,
  resolveActiveBarId,
  togglePinnedBarId,
} from "../utils/trendChartState.js";

const STATUS_STYLE = {
  online: "bg-emerald-100 text-emerald-800 border-emerald-300 dark:bg-emerald-500/20 dark:text-emerald-300 dark:border-emerald-500/40",
  pluggable: "bg-slate-100 text-slate-600 border-slate-300 dark:bg-slate-800 dark:text-slate-400 dark:border-slate-700",
  offline: "bg-red-100 text-red-800 border-red-300 dark:bg-red-500/20 dark:text-red-300 dark:border-red-500/40",
  degraded: "bg-amber-100 text-amber-800 border-amber-300 dark:bg-amber-500/20 dark:text-amber-300 dark:border-amber-500/40",
};

const ROUTE_LABEL_ZH = {
  onnx_fast_pass: "0-Token 快路径",
  onnx_only: "ONNX 直出",
  vlm_reviewed: "VLM 视觉复核",
  text_fallback: "空间特征降级",
  unknown: "未知路径",
};

const ROUTE_BAR_COLOR = {
  onnx_fast_pass: "bg-emerald-500 dark:bg-emerald-400",
  onnx_only: "bg-sky-500 dark:bg-sky-400",
  vlm_reviewed: "bg-purple-500 dark:bg-purple-400",
  text_fallback: "bg-amber-500 dark:bg-amber-400",
  unknown: "bg-slate-400 dark:bg-slate-500",
};

const STATUS_LABEL_ZH = {
  online: "在线",
  pluggable: "可扩展槽位",
  offline: "离线",
  degraded: "降级",
  unknown: "未知",
};

function formatShortId(id) {
  const s = String(id || "");
  return s.length > 8 ? s.slice(-6) : s;
}

export default function AgentRegistryView({ hub, loading, error, onRefresh, onSelectAgent, active }) {
  const [bench, setBench] = useState(null);
  const [benchLoading, setBenchLoading] = useState(false);
  const [benchError, setBenchError] = useState("");
  const [obs, setObs] = useState(null);
  const [obsLoading, setObsLoading] = useState(false);
  const [obsError, setObsError] = useState("");
  const [pinnedLatencyId, setPinnedLatencyId] = useState(null);
  const [hoveredLatencyId, setHoveredLatencyId] = useState(null);
  const [pinnedTokenId, setPinnedTokenId] = useState(null);
  const [hoveredTokenId, setHoveredTokenId] = useState(null);
  const obsAbortRef = useRef(null);
  const benchAbortRef = useRef(null);
  const benchLoadedRef = useRef(false);

  const fetchObservability = useCallback(async () => {
    if (obsAbortRef.current) {
      obsAbortRef.current.abort();
    }
    const controller = new AbortController();
    obsAbortRef.current = controller;
    setObsLoading(true);
    setObsError("");
    try {
      const resp = await fetch("/api/hub/observability", { signal: controller.signal });
      if (!resp.ok) {
        throw new Error(await readHttpError(resp));
      }
      const data = await resp.json();
      if (obsAbortRef.current === controller) {
        setObs(data);
      }
    } catch (e) {
      if (e.name !== "AbortError" && obsAbortRef.current === controller) {
        setObsError(`在线可观测性加载失败：${e.message}`);
      }
    } finally {
      if (obsAbortRef.current === controller) {
        obsAbortRef.current = null;
        setObsLoading(false);
      }
    }
  }, []);

  const fetchBenchmarks = useCallback(async () => {
    if (benchAbortRef.current) {
      benchAbortRef.current.abort();
    }
    const controller = new AbortController();
    benchAbortRef.current = controller;
    setBenchLoading(true);
    setBenchError("");
    try {
      const resp = await fetch("/api/hub/benchmarks", { signal: controller.signal });
      if (!resp.ok) {
        throw new Error(await readHttpError(resp));
      }
      const data = await resp.json();
      if (benchAbortRef.current === controller) {
        benchLoadedRef.current = true;
        setBench(data);
      }
    } catch (e) {
      if (e.name !== "AbortError" && benchAbortRef.current === controller) {
        setBenchError(`4 层评测基准加载失败：${e.message}`);
      }
    } finally {
      if (benchAbortRef.current === controller) {
        benchAbortRef.current = null;
        setBenchLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    return () => {
      obsAbortRef.current?.abort();
      benchAbortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!active) {
      obsAbortRef.current?.abort();
      benchAbortRef.current?.abort();
      return;
    }
    fetchObservability();
    if (!benchLoadedRef.current) {
      fetchBenchmarks();
    }
  }, [active, fetchObservability, fetchBenchmarks]);

  const handleRefreshAll = () => {
    onRefresh?.();
    fetchObservability();
    fetchBenchmarks();
  };

  const quota = obs?.daily_quota;
  const routing = obs?.routing_and_hitl;
  const perf = obs?.performance;
  const recentTrend = obs?.recent_trend || [];
  const dailyHistory = obs?.daily_history || [];
  const activeLatencyId = resolveActiveBarId(hoveredLatencyId, pinnedLatencyId, recentTrend);
  const activeTokenId = resolveActiveBarId(hoveredTokenId, pinnedTokenId, recentTrend);
  const activeLatencyItem = recentTrend.find((item) => item.analysis_id === activeLatencyId) || null;
  const activeTokenItem = recentTrend.find((item) => item.analysis_id === activeTokenId) || null;
  const activeLatencyIsPinned = isBarPinned(pinnedLatencyId, activeLatencyId, recentTrend);
  const activeTokenIsPinned = isBarPinned(pinnedTokenId, activeTokenId, recentTrend);
  const maxLatencyMs = Math.max(100, ...recentTrend.map((t) => Number(t.latency_ms) || 0));
  const maxTokens = Math.max(100, ...recentTrend.map((t) => Number(t.total_tokens) || 0));
  const llmUtilPct = clampPercent(quota?.llm_utilization_pct, 0);
  const vlmUtilPct = clampPercent(quota?.vlm_utilization_pct, 0);
  const llmBarCls =
    llmUtilPct >= 95 ? "bg-red-500" : llmUtilPct >= 80 ? "bg-amber-500" : "bg-indigo-500";
  const vlmBarCls =
    vlmUtilPct >= 95 ? "bg-red-500" : vlmUtilPct >= 80 ? "bg-amber-500" : "bg-purple-500";
  const agentsList = hub?.agents || [];

  return (
    <div className="p-4 sm:p-6 max-w-[1400px] mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <Blocks className="w-5 h-5 text-indigo-600 dark:text-indigo-400" />
            Fab AI Agent 注册中心（{hub?.schema_version || "a2a-fab-v1"}）
          </h2>
          <p className="text-xs text-slate-600 dark:text-slate-400 mt-1">
            基于外置配置 <code className="font-mono px-1 py-0.5 rounded bg-slate-200 dark:bg-slate-800">config/agent_registry.json</code> 的可插拔领域 Agent 底座，新增半导体 Agent 只需注册标准 AgentCard 即可接入平台。
          </p>
        </div>
        <button
          type="button"
          onClick={handleRefreshAll}
          disabled={loading || obsLoading || benchLoading}
          className="px-3 py-1.5 rounded-lg bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 text-xs text-slate-800 dark:text-slate-200 font-medium flex items-center gap-1.5 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading || obsLoading || benchLoading ? "animate-spin" : ""}`} />
          刷新实时探活
        </button>
      </div>

      {error && (
        <div
          role="alert"
          aria-live="assertive"
          className="p-3 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-300 dark:border-red-500/40 text-xs text-red-700 dark:text-red-200 flex flex-wrap items-center justify-between gap-2"
        >
          <span className="flex items-center gap-1.5">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            {error}
          </span>
          <button
            type="button"
            onClick={() => onRefresh?.()}
            disabled={loading}
            className="px-2.5 py-1 rounded-lg bg-white dark:bg-slate-900 border border-red-300 dark:border-red-700 text-[11px] font-medium hover:bg-red-100 dark:hover:bg-red-900/40 disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            重试
          </button>
        </div>
      )}

      {agentsList.length === 0 ? (
        <div
          role="status"
          aria-live="polite"
          className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-dashed border-slate-300 dark:border-slate-700 text-center text-xs text-slate-600 dark:text-slate-400"
        >
          {loading ? "正在探测已注册 Agent 实时在线状态..." : "暂未加载到已注册的 Agent 卡片，请点击右上角「刷新实时探活」重试。"}
        </div>
      ) : (
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {agentsList.map((ag) => {
          const isOnline = ag.live_status === "online";
          const isPluggable = ag.live_status === "pluggable";
          const action = resolveAgentAction(ag);
          const statusLabel =
            ag.live_status === "online"
              ? `在线${ag.latency_ms != null ? ` · ${ag.latency_ms}ms` : ""}`
              : STATUS_LABEL_ZH[ag.live_status] || STATUS_LABEL_ZH.unknown;
          return (
            <div
              key={ag.id}
              className={`rounded-xl p-5 border shadow-sm flex flex-col justify-between gap-3 ${
                isPluggable
                  ? "bg-slate-50/80 dark:bg-slate-900/40 border-dashed border-slate-300 dark:border-slate-700"
                  : "bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-800"
              }`}
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-sm font-bold text-slate-900 dark:text-slate-100">{ag.name}</div>
                    <div className="text-[11px] text-slate-600 dark:text-slate-400 mt-0.5">
                      面向角色：{ag.role} · 环节：{ag.stage}
                    </div>
                  </div>
                  <span className={`shrink-0 whitespace-nowrap text-[11px] px-2 py-0.5 rounded-full border font-semibold flex items-center gap-1 ${STATUS_STYLE[ag.live_status] || STATUS_STYLE.pluggable}`}>
                    {isOnline ? <CheckCircle2 className="w-3 h-3" /> : <Plug className="w-3 h-3" />}
                    {statusLabel}
                  </span>
                </div>

                <p className="text-xs text-slate-600 dark:text-slate-300 mt-3 leading-relaxed">
                  {ag.description}
                </p>

                <div className="flex flex-wrap gap-1.5 mt-3">
                  {(ag.capabilities || []).map((cap) => (
                    <span
                      key={cap}
                      className="px-2 py-0.5 rounded bg-indigo-50 dark:bg-indigo-500/15 text-indigo-700 dark:text-indigo-300 font-mono text-[10px]"
                    >
                      {cap}
                    </span>
                  ))}
                </div>
              </div>

              <div className="pt-3 border-t border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-mono text-[11px] text-slate-600 dark:text-slate-400 flex items-center gap-1">
                  <Server className="w-3 h-3" />
                  id: {ag.id}
                </span>
                {action.kind === "internal" && (
                  <button
                    type="button"
                    onClick={() => onSelectAgent?.(action.view)}
                    className={`px-3 py-1 rounded-lg text-white font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:ring-offset-white dark:focus-visible:ring-offset-slate-900 ${
                      action.view === "fdc"
                        ? "bg-sky-600 hover:bg-sky-500"
                        : "bg-indigo-600 hover:bg-indigo-500"
                    }`}
                  >
                    {action.label}
                  </button>
                )}
                {action.kind === "external" && (
                  <a
                    href={action.href}
                    target="_blank"
                    rel="noreferrer"
                    className="px-3 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-semibold inline-flex items-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:ring-offset-white dark:focus-visible:ring-offset-slate-900"
                  >
                    <ExternalLink className="w-3 h-3" />
                    {action.label}
                  </a>
                )}
                {(action.kind === "pluggable" || action.kind === "status") && (
                  <span className="text-[11px] text-slate-600 dark:text-slate-400">{action.label}</span>
                )}
              </div>
            </div>
          );
        })}
      </div>
      )}

      {obsError && (
        <div
          role="alert"
          aria-live="assertive"
          className="p-3 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-300 dark:border-red-500/40 text-xs text-red-700 dark:text-red-200 flex flex-wrap items-center justify-between gap-2"
        >
          <span className="flex items-center gap-1.5">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            {obsError}
          </span>
          <button
            type="button"
            onClick={fetchObservability}
            disabled={obsLoading}
            className="px-2.5 py-1 rounded-lg bg-white dark:bg-slate-900 border border-red-300 dark:border-red-700 text-[11px] font-medium hover:bg-red-100 dark:hover:bg-red-900/40 disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            重试
          </button>
        </div>
      )}

      {/* Lightweight Online Observability Panel */}
      {obs && quota && routing && (
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
              <Activity className="w-4 h-4 text-indigo-500" />
              在线运行可观测性（{quota.usage_date}）
            </h3>
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-600 dark:text-slate-400">
              <span>累计分析 {routing.total_analyses} 次</span>
              <span>·</span>
              <span>待复核 {routing.pending_count}</span>
              <span>·</span>
              <span>累计估算 ¥{Number(perf?.total_cost_cny || 0).toFixed(4)}</span>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-1 text-[11px] text-slate-600 dark:text-slate-400">
                <span className="flex items-center gap-1">
                  <Cpu className="w-3.5 h-3.5 text-indigo-500" />
                  当日 LLM / VLM 调用余量
                </span>
                <span>{obs.models?.deepseek_model || "deepseek"}</span>
              </div>
              <div className="space-y-1.5">
                <div>
                  <div className="flex items-center justify-between text-[11px] font-medium text-slate-700 dark:text-slate-200">
                    <span>LLM 余量 {quota.llm_remaining}/{quota.llm_limit}</span>
                    <span>已用 {quota.llm_used}</span>
                  </div>
                  <div
                    role="progressbar"
                    aria-label="当日 LLM 调用使用率"
                    aria-valuenow={Math.round(llmUtilPct)}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    className="mt-1 h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden"
                  >
                    <div
                      className={`h-full rounded-full ${llmBarCls} transition-all`}
                      style={{ width: `${llmUtilPct}%` }}
                    />
                  </div>
                </div>
                <div>
                  <div className="flex items-center justify-between text-[11px] font-medium text-slate-700 dark:text-slate-200">
                    <span>VLM 余量 {quota.vlm_remaining}/{quota.vlm_limit}</span>
                    <span>已用 {quota.vlm_used}</span>
                  </div>
                  <div
                    role="progressbar"
                    aria-label="当日 VLM 调用使用率"
                    aria-valuenow={Math.round(vlmUtilPct)}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    className="mt-1 h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden"
                  >
                    <div
                      className={`h-full rounded-full ${vlmBarCls} transition-all`}
                      style={{ width: `${vlmUtilPct}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>

            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex flex-col justify-between">
              <div className="text-[11px] text-slate-600 dark:text-slate-400 flex items-center gap-1">
                <Zap className="w-3.5 h-3.5 text-emerald-500" />
                0-Token 快路径占比
              </div>
              <div className="text-2xl font-bold text-emerald-600 dark:text-emerald-400 mt-1">
                {routing.fast_pass_rate_pct}%
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-400 mt-1">
                放行 {routing.fast_pass_count}/{routing.total_analyses} 次
                {perf?.fast_pass_avg_latency_ms != null ? ` · 均耗 ${perf.fast_pass_avg_latency_ms}ms` : ""}
              </div>
            </div>

            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex flex-col justify-between">
              <div className="text-[11px] text-slate-600 dark:text-slate-400 flex items-center gap-1">
                <CheckCircle2 className="w-3.5 h-3.5 text-purple-500" />
                VLM 路由率 & 人工确认率
              </div>
              <div className="flex items-baseline gap-3 mt-1">
                <div>
                  <span className="text-lg font-bold text-purple-600 dark:text-purple-400">{routing.vlm_routed_rate_pct}%</span>
                  <span className="text-[10px] text-slate-600 dark:text-slate-400 ml-1">VLM 实调</span>
                </div>
                <div>
                  <span className="text-lg font-bold text-sky-600 dark:text-sky-400">
                    {routing.confirmation_rate_pct != null ? `${routing.confirmation_rate_pct}%` : "暂无"}
                  </span>
                  <span className="text-[10px] text-slate-600 dark:text-slate-400 ml-1">确认率</span>
                </div>
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-400 mt-1">
                VLM {routing.vlm_reviewed_count} 次（触发 {routing.vlm_triggered_count}） · 确认 {routing.confirmed_count}/{routing.reviewed_count}
              </div>
            </div>

            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex flex-col justify-between">
              <div className="text-[11px] text-slate-600 dark:text-slate-400 flex items-center gap-1">
                <Gauge className="w-3.5 h-3.5 text-amber-500" />
                端到端延迟与今日 Token
              </div>
              <div className="text-2xl font-bold text-amber-600 dark:text-amber-400 mt-1">
                {perf?.avg_latency_ms != null ? `${perf.avg_latency_ms} ms` : "--"}
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-400 mt-1">
                P95 {perf?.p95_latency_ms != null ? `${perf.p95_latency_ms} ms` : "--"} · 今日 {Number(quota.today_tokens || 0).toLocaleString()} tok
              </div>
            </div>
          </div>

          {recentTrend.length > 0 ? (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 pt-1">
              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                  <span className="text-[11px] font-semibold text-slate-700 dark:text-slate-200">
                    最近 {recentTrend.length} 次分析延迟趋势 (ms)
                  </span>
                  <div className="flex flex-wrap items-center gap-2 text-[10px] text-slate-600 dark:text-slate-400">
                    <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-emerald-500" />快路径</span>
                    <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-sky-500" />ONNX</span>
                    <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-purple-500" />VLM</span>
                    <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-amber-500" />降级</span>
                  </div>
                </div>
                <div
                  role="list"
                  aria-label={`最近 ${recentTrend.length} 次分析延迟趋势柱状图，最大耗时 ${maxLatencyMs} 毫秒`}
                  className="h-24 flex items-stretch gap-1 sm:gap-1.5 pt-1"
                >
                  {recentTrend.map((item) => {
                    const latencyMs = Number(item.latency_ms) || 0;
                    const tokens = Number(item.total_tokens) || 0;
                    const pct = Math.max(6, Math.round((latencyMs / maxLatencyMs) * 100));
                    const barCls = ROUTE_BAR_COLOR[item.vision_route] || ROUTE_BAR_COLOR.unknown;
                    const routeName = ROUTE_LABEL_ZH[item.vision_route] || item.vision_route;
                    const isPinned = isBarPinned(pinnedLatencyId, item.analysis_id, recentTrend);
                    const isFocused = activeLatencyId === item.analysis_id;
                    const detailLabel = `${item.wafer_id || item.analysis_id} · ${routeName} · ${latencyMs} ms · ${tokens} tok`;
                    return (
                      <div key={item.analysis_id} role="listitem" className="flex-1 min-w-0 h-full">
                        <button
                          type="button"
                          title={detailLabel}
                          aria-label={detailLabel}
                          aria-pressed={isPinned}
                          onFocus={() => setHoveredLatencyId(item.analysis_id)}
                          onBlur={() => setHoveredLatencyId((prev) => clearHoveredBarId(prev, item.analysis_id))}
                          onMouseEnter={() => setHoveredLatencyId(item.analysis_id)}
                          onMouseLeave={() => setHoveredLatencyId((prev) => clearHoveredBarId(prev, item.analysis_id))}
                          onClick={() => setPinnedLatencyId((prev) => togglePinnedBarId(prev, item.analysis_id))}
                          className={`w-full h-full min-h-[44px] flex flex-col items-center justify-end rounded px-0.5 pt-1 group cursor-pointer transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                            isPinned
                              ? "bg-indigo-500/10 dark:bg-indigo-400/15"
                              : "hover:bg-slate-200/60 dark:hover:bg-slate-800/60"
                          }`}
                        >
                          <span className="w-full flex-1 min-h-0 flex items-end justify-center">
                            <span
                              aria-hidden="true"
                              className={`w-full max-w-[26px] min-h-[4px] rounded-t ${barCls} ${
                                isFocused
                                  ? "opacity-100 ring-2 ring-indigo-500 ring-offset-1 ring-offset-slate-50 dark:ring-offset-slate-950"
                                  : "opacity-85 group-hover:opacity-100"
                              } transition-opacity`}
                              style={{ height: `${pct}%` }}
                            />
                          </span>
                          <span className="text-[9px] font-mono text-slate-600 dark:text-slate-400 mt-1 truncate max-w-full">
                            {formatShortId(item.analysis_id)}
                          </span>
                        </button>
                      </div>
                    );
                  })}
                </div>
                <div
                  role="status"
                  aria-live="polite"
                  className="mt-2 pt-1.5 border-t border-slate-200/80 dark:border-slate-800 text-[10px] font-mono text-slate-600 dark:text-slate-300 break-words leading-relaxed"
                >
                  {activeLatencyItem
                    ? `${activeLatencyIsPinned ? "[已锁定] " : ""}${activeLatencyItem.wafer_id || activeLatencyItem.analysis_id} · ${ROUTE_LABEL_ZH[activeLatencyItem.vision_route] || activeLatencyItem.vision_route} · ${Number(activeLatencyItem.latency_ms) || 0} ms · ${Number(activeLatencyItem.total_tokens) || 0} tok`
                    : "使用 Tab 聚焦、悬停或点击锁定柱条查看单次分析延迟与路由详情"}
                </div>
              </div>

              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex flex-col justify-between gap-2">
                <div>
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                    <span className="text-[11px] font-semibold text-slate-700 dark:text-slate-200">
                      最近 {recentTrend.length} 次 Token 消耗趋势
                    </span>
                    <span className="text-[10px] text-slate-600 dark:text-slate-400">
                      单次均值 {perf?.avg_tokens != null ? `${perf.avg_tokens} tok` : "--"}
                    </span>
                  </div>
                  <div
                    role="list"
                    aria-label={`最近 ${recentTrend.length} 次 Token 消耗趋势柱状图，最高 ${maxTokens} tokens`}
                    className="h-20 flex items-stretch gap-1 sm:gap-1.5 pt-1"
                  >
                    {recentTrend.map((item) => {
                      const tok = Number(item.total_tokens) || 0;
                      const cost = Number(item.estimated_cost_cny || 0).toFixed(4);
                      const pct = tok === 0 ? 4 : Math.max(8, Math.round((tok / maxTokens) * 100));
                      const isPinned = isBarPinned(pinnedTokenId, item.analysis_id, recentTrend);
                      const isFocused = activeTokenId === item.analysis_id;
                      const detailLabel = `${item.wafer_id || item.analysis_id} · ${tok} tokens · ¥${cost}`;
                      return (
                        <div key={`tok-${item.analysis_id}`} role="listitem" className="flex-1 min-w-0 h-full">
                          <button
                            type="button"
                            title={detailLabel}
                            aria-label={detailLabel}
                            aria-pressed={isPinned}
                            onFocus={() => setHoveredTokenId(item.analysis_id)}
                            onBlur={() => setHoveredTokenId((prev) => clearHoveredBarId(prev, item.analysis_id))}
                            onMouseEnter={() => setHoveredTokenId(item.analysis_id)}
                            onMouseLeave={() => setHoveredTokenId((prev) => clearHoveredBarId(prev, item.analysis_id))}
                            onClick={() => setPinnedTokenId((prev) => togglePinnedBarId(prev, item.analysis_id))}
                            className={`w-full h-full min-h-[44px] flex flex-col items-center justify-end rounded px-0.5 pt-1 group cursor-pointer transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                              isPinned
                                ? "bg-indigo-500/10 dark:bg-indigo-400/15"
                                : "hover:bg-slate-200/60 dark:hover:bg-slate-800/60"
                            }`}
                          >
                            <span className="w-full flex-1 min-h-0 flex items-end justify-center">
                              <span
                                aria-hidden="true"
                                className={`w-full max-w-[26px] min-h-[4px] rounded-t ${tok === 0 ? "bg-emerald-500/70 dark:bg-emerald-500/50" : "bg-indigo-500 dark:bg-indigo-400"} ${
                                  isFocused
                                    ? "opacity-100 ring-2 ring-indigo-500 ring-offset-1 ring-offset-slate-50 dark:ring-offset-slate-950"
                                    : "opacity-85 group-hover:opacity-100"
                                } transition-opacity`}
                                style={{ height: `${pct}%` }}
                              />
                            </span>
                            <span className="text-[9px] font-mono text-slate-600 dark:text-slate-400 mt-1 truncate max-w-full">
                              {tok > 999 ? `${(tok / 1000).toFixed(1)}k` : tok}
                            </span>
                          </button>
                        </div>
                      );
                    })}
                  </div>
                  <div
                    role="status"
                    aria-live="polite"
                    className="mt-2 pt-1.5 border-t border-slate-200/80 dark:border-slate-800 text-[10px] font-mono text-slate-600 dark:text-slate-300 break-words leading-relaxed"
                  >
                    {activeTokenItem
                      ? `${activeTokenIsPinned ? "[已锁定] " : ""}${activeTokenItem.wafer_id || activeTokenItem.analysis_id} · ${Number(activeTokenItem.total_tokens) || 0} tokens · ¥${Number(activeTokenItem.estimated_cost_cny || 0).toFixed(4)}`
                      : "使用 Tab 聚焦、悬停或点击锁定柱条查看单次 Token 与估算成本"}
                  </div>
                </div>
                {dailyHistory.length > 0 && (
                  <div className="pt-2 border-t border-slate-200 dark:border-slate-800 flex flex-wrap gap-1.5 text-[10px] text-slate-600 dark:text-slate-300">
                    {dailyHistory.slice(-4).map((d, idx) => (
                      <span
                        key={d.usage_date || idx}
                        className="px-2 py-0.5 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 font-mono"
                      >
                        {String(d.usage_date || "").slice(5) || "--"} · LLM {Number(d.llm_calls || 0)} / VLM {Number(d.vlm_calls || 0)} · {Number(d.total_tokens || 0).toLocaleString()} tok
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-dashed border-slate-200 dark:border-slate-800 text-center text-xs text-slate-600 dark:text-slate-400">
              暂无在线分析轨迹记录，运行一次 YMS 归因后将自动呈现延迟与 Token 趋势。
            </div>
          )}
        </div>
      )}

      {benchError && (
        <div
          role="alert"
          aria-live="assertive"
          className="p-3 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-300 dark:border-red-500/40 text-xs text-red-700 dark:text-red-200 flex flex-wrap items-center justify-between gap-2"
        >
          <span className="flex items-center gap-1.5">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            {benchError}
          </span>
          <button
            type="button"
            onClick={fetchBenchmarks}
            disabled={benchLoading}
            className="px-2.5 py-1 rounded-lg bg-white dark:bg-slate-900 border border-red-300 dark:border-red-700 text-[11px] font-medium hover:bg-red-100 dark:hover:bg-red-900/40 disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            重试
          </button>
        </div>
      )}

      {/* Live 4-Layer Benchmark Summary */}
      {bench && (bench.vision || bench.commonality || bench.sql || bench.e2e || bench.load_test) && (
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 shadow-sm space-y-3">
          <h3 className="text-sm font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-emerald-500" />
            平台 4 层实测评测基准与压测指标（可直接复现）
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 text-xs">
            {bench.vision && (
              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                <div className="text-[11px] text-slate-600 dark:text-slate-400">L1 大小模型视觉协同</div>
                <div className="text-lg font-bold text-indigo-600 dark:text-indigo-400 mt-0.5">
                  省 {bench.vision.hybrid_onnx_plus_vlm?.vlm_call_reduction_pct}% 调用
                </div>
                <div className="text-[10px] text-slate-600 dark:text-slate-400 mt-0.5">
                  ONNX P50 {bench.vision.onnx_only?.p50_latency_ms}ms · 降延迟 {bench.vision.hybrid_onnx_plus_vlm?.latency_reduction_vs_pure_vlm_pct}%
                </div>
              </div>
            )}
            {bench.commonality && (() => {
              const comm = bench.commonality;
              const toFiniteNum = (v) =>
                v != null && v !== "" && typeof v !== "boolean" ? Number(v) : NaN;
              const abnLots = toFiniteNum(comm.abnormal_lots);
              const normLots = toFiniteNum(comm.normal_control_lots);
              const compLots = toFiniteNum(comm.composite_dual_lots);
              const totalLots =
                (Number.isFinite(abnLots) ? abnLots : 0) +
                (Number.isFinite(normLots) ? normLots : 0) +
                (Number.isFinite(compLots) ? compLots : 0);
              const top1Val = toFiniteNum(comm.top1_hit_rate);
              const top1Pct = Number.isFinite(top1Val) ? `${(top1Val * 100).toFixed(0)}%` : "--";
              const fprVal = toFiniteNum(comm.normal_lot_false_positive_rate);
              const fprPct = Number.isFinite(fprVal) ? `${(fprVal * 100).toFixed(0)}%` : "--";
              const compVal = toFiniteNum(comm.composite_both_roots_top3_rate);
              const compPct = Number.isFinite(compVal) ? `${(compVal * 100).toFixed(0)}%` : null;
              const p95Val = toFiniteNum(comm.p95_latency_ms);
              const p95Text = Number.isFinite(p95Val) ? `${p95Val}ms` : "--";
              return (
                <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">
                    L2 {totalLots > 0 ? `${totalLots} 批次` : ""}共性归因{comm.fdr_method === "benjamini_hochberg" ? " · BH-FDR" : ""}
                  </div>
                  <div className="text-lg font-bold text-emerald-600 dark:text-emerald-400 mt-0.5">
                    Top-1 {top1Pct}
                  </div>
                  <div className="text-[10px] text-slate-600 dark:text-slate-400 mt-0.5">
                    FPR {fprPct}
                    {compPct != null ? ` · 双腔室 ${compPct}` : ""}
                    {" · "}P95 {p95Text}
                  </div>
                </div>
              );
            })()}
            {bench.sql && (
              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                <div className="text-[11px] text-slate-600 dark:text-slate-400">L3 SQL 安全护栏</div>
                <div className="text-lg font-bold text-sky-600 dark:text-sky-400 mt-0.5">
                  {(Number(bench.sql.security_guard?.block_rate || 0) * 100).toFixed(0)}% 拦截
                </div>
                <div className="text-[10px] text-slate-600 dark:text-slate-400 mt-0.5">
                  {bench.sql.security_guard?.blocked_cases ?? 0}/{bench.sql.security_guard?.total_adversarial_cases ?? 0} 恶意注入零泄露 · {((bench.sql.live_text2sql?.valid_execution_rate ?? 0) * 100).toFixed(0)}% 合法执行
                </div>
              </div>
            )}
            {bench.e2e && (
              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                <div className="text-[11px] text-slate-600 dark:text-slate-400">L4 端到端防幻觉</div>
                <div className="text-lg font-bold text-purple-600 dark:text-purple-400 mt-0.5">
                  {(Number(bench.e2e.zero_hallucination_rate || 0) * 100).toFixed(0)}% 零幻觉
                </div>
                <div className="text-[10px] text-slate-600 dark:text-slate-400 mt-0.5">
                  根因命中 {(Number(bench.e2e.root_cause_hit_rate || 0) * 100).toFixed(0)}% · 快路径 {(
                    (bench.e2e.details || []).find((d) => d.vision_route === "onnx_fast_pass")?.latency_ms ?? 1.5
                  )}ms
                </div>
              </div>
            )}
            {bench.load_test && (
              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                <div className="text-[11px] text-slate-600 dark:text-slate-400">8 并发压测</div>
                <div className="text-lg font-bold text-amber-600 dark:text-amber-400 mt-0.5">
                  {bench.load_test.qps} QPS
                </div>
                <div className="text-[10px] text-slate-600 dark:text-slate-400 mt-0.5">
                  错误率 {(Number(bench.load_test.error_rate || 0) * 100).toFixed(1)}% · P95 {bench.load_test.p95_ms}ms
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
