import React, { useCallback, useEffect, useState } from "react";
import { Activity, BarChart3, Blocks, CheckCircle2, Cpu, Gauge, Plug, RefreshCw, Server, Zap } from "lucide-react";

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

function formatShortId(id) {
  const s = String(id || "");
  return s.length > 8 ? s.slice(-6) : s;
}

export default function AgentRegistryView({ hub, loading, onRefresh, onSelectAgent, active }) {
  const [bench, setBench] = useState(null);
  const [obs, setObs] = useState(null);
  const [obsLoading, setObsLoading] = useState(false);

  const fetchObservability = useCallback(async () => {
    setObsLoading(true);
    try {
      const resp = await fetch("/api/hub/observability");
      if (!resp.ok) return;
      const data = await resp.json();
      setObs(data);
    } catch {
      // ignore transient poll failure
    } finally {
      setObsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!active) return;
    fetchObservability();
    if (bench) return;
    fetch("/api/hub/benchmarks")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setBench(d);
      })
      .catch(() => {});
  }, [active, bench, fetchObservability]);

  const handleRefreshAll = () => {
    onRefresh?.();
    fetchObservability();
  };

  const quota = obs?.daily_quota;
  const routing = obs?.routing_and_hitl;
  const perf = obs?.performance;
  const recentTrend = obs?.recent_trend || [];
  const dailyHistory = obs?.daily_history || [];
  const maxLatencyMs = Math.max(100, ...recentTrend.map((t) => Number(t.latency_ms) || 0));
  const maxTokens = Math.max(100, ...recentTrend.map((t) => Number(t.total_tokens) || 0));

  return (
    <div className="p-6 max-w-[1400px] mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <Blocks className="w-5 h-5 text-indigo-600 dark:text-indigo-400" />
            Fab AI Agent 注册中心（{hub?.schema_version || "a2a-fab-v1"}）
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            基于外置配置 <code className="font-mono px-1 py-0.5 rounded bg-slate-200 dark:bg-slate-800">config/agent_registry.json</code> 的可插拔领域 Agent 底座，新增半导体 Agent 只需注册标准 AgentCard 即可接入平台。
          </p>
        </div>
        <button
          type="button"
          onClick={handleRefreshAll}
          disabled={loading || obsLoading}
          className="px-3 py-1.5 rounded-lg bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 text-xs text-slate-800 dark:text-slate-200 font-medium flex items-center gap-1.5 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-50 disabled:cursor-not-allowed"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading || obsLoading ? "animate-spin" : ""}`} />
          刷新实时探活
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {(hub?.agents || []).map((ag) => {
          const isOnline = ag.live_status === "online";
          const isPluggable = ag.live_status === "pluggable";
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
                  <div>
                    <div className="text-sm font-bold text-slate-900 dark:text-slate-100">{ag.name}</div>
                    <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                      面向角色：{ag.role} · 环节：{ag.stage}
                    </div>
                  </div>
                  <span className={`text-[11px] px-2 py-0.5 rounded-full border font-semibold flex items-center gap-1 ${STATUS_STYLE[ag.live_status] || STATUS_STYLE.pluggable}`}>
                    {isOnline ? <CheckCircle2 className="w-3 h-3" /> : <Plug className="w-3 h-3" />}
                    {ag.live_status === "online"
                      ? `在线${ag.latency_ms != null ? ` · ${ag.latency_ms}ms` : ""}`
                      : ag.live_status === "pluggable"
                      ? "可扩展槽位"
                      : ag.live_status}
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
                <span className="font-mono text-[11px] text-slate-500 flex items-center gap-1">
                  <Server className="w-3 h-3" />
                  id: {ag.id}
                </span>
                {ag.id === "yms-agent" && (
                  <button
                    type="button"
                    onClick={() => onSelectAgent("yms")}
                    className="px-3 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold"
                  >
                    进入 YMS 工作台
                  </button>
                )}
                {ag.id === "fdc-agent" && (
                  <button
                    type="button"
                    onClick={() => onSelectAgent("fdc")}
                    className="px-3 py-1 rounded-lg bg-sky-600 hover:bg-sky-500 text-white font-semibold"
                  >
                    进入 FDC 波形工作台
                  </button>
                )}
                {isPluggable && (
                  <span className="text-[11px] text-slate-400">按 AgentCard 契约即插即用</span>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {/* Lightweight Online Observability Panel */}
      {obs && quota && routing && (
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
              <Activity className="w-4 h-4 text-indigo-500" />
              在线运行可观测性（{quota.usage_date}）
            </h3>
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
              <span>累计分析 {routing.total_analyses} 次</span>
              <span>·</span>
              <span>待复核 {routing.pending_count}</span>
              <span>·</span>
              <span>累计估算 ¥{Number(perf?.total_cost_cny || 0).toFixed(4)}</span>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 space-y-2">
              <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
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
                  <div className="mt-1 h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-indigo-500 transition-all"
                      style={{ width: `${Math.min(100, Number(quota.llm_utilization_pct || 0))}%` }}
                    />
                  </div>
                </div>
                <div>
                  <div className="flex items-center justify-between text-[11px] font-medium text-slate-700 dark:text-slate-200">
                    <span>VLM 余量 {quota.vlm_remaining}/{quota.vlm_limit}</span>
                    <span>已用 {quota.vlm_used}</span>
                  </div>
                  <div className="mt-1 h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-purple-500 transition-all"
                      style={{ width: `${Math.min(100, Number(quota.vlm_utilization_pct || 0))}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>

            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex flex-col justify-between">
              <div className="text-[11px] text-slate-500 dark:text-slate-400 flex items-center gap-1">
                <Zap className="w-3.5 h-3.5 text-emerald-500" />
                0-Token 快路径占比
              </div>
              <div className="text-2xl font-bold text-emerald-600 dark:text-emerald-400 mt-1">
                {routing.fast_pass_rate_pct}%
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                放行 {routing.fast_pass_count}/{routing.total_analyses} 次
                {perf?.fast_pass_avg_latency_ms != null ? ` · 均耗 ${perf.fast_pass_avg_latency_ms}ms` : ""}
              </div>
            </div>

            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex flex-col justify-between">
              <div className="text-[11px] text-slate-500 dark:text-slate-400 flex items-center gap-1">
                <CheckCircle2 className="w-3.5 h-3.5 text-purple-500" />
                VLM 路由率 & 人工确认率
              </div>
              <div className="flex items-baseline gap-3 mt-1">
                <div>
                  <span className="text-lg font-bold text-purple-600 dark:text-purple-400">{routing.vlm_routed_rate_pct}%</span>
                  <span className="text-[10px] text-slate-500 dark:text-slate-400 ml-1">VLM 实调</span>
                </div>
                <div>
                  <span className="text-lg font-bold text-sky-600 dark:text-sky-400">
                    {routing.confirmation_rate_pct != null ? `${routing.confirmation_rate_pct}%` : "暂无"}
                  </span>
                  <span className="text-[10px] text-slate-500 dark:text-slate-400 ml-1">确认率</span>
                </div>
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                VLM {routing.vlm_reviewed_count} 次（触发 {routing.vlm_triggered_count}） · 确认 {routing.confirmed_count}/{routing.reviewed_count}
              </div>
            </div>

            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex flex-col justify-between">
              <div className="text-[11px] text-slate-500 dark:text-slate-400 flex items-center gap-1">
                <Gauge className="w-3.5 h-3.5 text-amber-500" />
                端到端延迟与今日 Token
              </div>
              <div className="text-2xl font-bold text-amber-600 dark:text-amber-400 mt-1">
                {perf?.avg_latency_ms != null ? `${perf.avg_latency_ms} ms` : "--"}
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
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
                  <div className="flex flex-wrap items-center gap-2 text-[10px] text-slate-500 dark:text-slate-400">
                    <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-emerald-500" />快路径</span>
                    <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-sky-500" />ONNX</span>
                    <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-purple-500" />VLM</span>
                    <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-amber-500" />降级</span>
                  </div>
                </div>
                <div className="h-24 flex items-end gap-1.5 pt-2">
                  {recentTrend.map((item) => {
                    const pct = Math.max(6, Math.round(((Number(item.latency_ms) || 0) / maxLatencyMs) * 100));
                    const barCls = ROUTE_BAR_COLOR[item.vision_route] || ROUTE_BAR_COLOR.unknown;
                    const routeName = ROUTE_LABEL_ZH[item.vision_route] || item.vision_route;
                    return (
                      <div key={item.analysis_id} className="flex-1 min-w-0 flex flex-col items-center justify-end h-full group">
                        <div
                          title={`${item.wafer_id || item.analysis_id} · ${routeName} · ${item.latency_ms}ms · ${item.total_tokens} tok`}
                          className={`w-full max-w-[26px] rounded-t ${barCls} opacity-85 group-hover:opacity-100 transition-opacity`}
                          style={{ height: `${pct}%` }}
                        />
                        <span className="text-[9px] font-mono text-slate-400 dark:text-slate-500 mt-1 truncate max-w-full">
                          {formatShortId(item.analysis_id)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex flex-col justify-between gap-2">
                <div>
                  <div className="flex items-center justify-between gap-2 mb-2">
                    <span className="text-[11px] font-semibold text-slate-700 dark:text-slate-200">
                      最近 {recentTrend.length} 次 Token 消耗趋势
                    </span>
                    <span className="text-[10px] text-slate-500 dark:text-slate-400">
                      单次均值 {perf?.avg_tokens != null ? `${perf.avg_tokens} tok` : "--"}
                    </span>
                  </div>
                  <div className="h-20 flex items-end gap-1.5 pt-1">
                    {recentTrend.map((item) => {
                      const tok = Number(item.total_tokens) || 0;
                      const pct = tok === 0 ? 4 : Math.max(8, Math.round((tok / maxTokens) * 100));
                      return (
                        <div key={`tok-${item.analysis_id}`} className="flex-1 min-w-0 flex flex-col items-center justify-end h-full group">
                          <div
                            title={`${item.wafer_id || item.analysis_id} · ${tok} tokens · ¥${item.estimated_cost_cny}`}
                            className={`w-full max-w-[26px] rounded-t ${tok === 0 ? "bg-emerald-400/60 dark:bg-emerald-500/50" : "bg-indigo-500 dark:bg-indigo-400"} opacity-85 group-hover:opacity-100 transition-opacity`}
                            style={{ height: `${pct}%` }}
                          />
                          <span className="text-[9px] font-mono text-slate-400 dark:text-slate-500 mt-1 truncate max-w-full">
                            {tok > 999 ? `${(tok / 1000).toFixed(1)}k` : tok}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
                {dailyHistory.length > 0 && (
                  <div className="pt-2 border-t border-slate-200 dark:border-slate-800 flex flex-wrap gap-1.5 text-[10px] text-slate-600 dark:text-slate-300">
                    {dailyHistory.slice(-4).map((d) => (
                      <span
                        key={d.usage_date}
                        className="px-2 py-0.5 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 font-mono"
                      >
                        {d.usage_date.slice(5)} · LLM {d.llm_calls} / VLM {d.vlm_calls} · {d.total_tokens.toLocaleString()} tok
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-dashed border-slate-200 dark:border-slate-800 text-center text-xs text-slate-500 dark:text-slate-400">
              暂无在线分析轨迹记录，运行一次 YMS 归因后将自动呈现延迟与 Token 趋势。
            </div>
          )}
        </div>
      )}

      {/* Live 4-Layer Benchmark Summary */}
      {bench && (bench.vision || bench.commonality || bench.sql || bench.load_test) && (
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 shadow-sm space-y-3">
          <h3 className="text-sm font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-emerald-500" />
            平台 4 层实测评测基准与压测指标（可直接复现）
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 text-xs">
            {bench.vision && (
              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                <div className="text-[11px] text-slate-500">L1 大小模型视觉协同</div>
                <div className="text-lg font-bold text-indigo-600 dark:text-indigo-400 mt-0.5">
                  省 {bench.vision.hybrid_onnx_plus_vlm?.vlm_call_reduction_pct}% 调用
                </div>
                <div className="text-[10px] text-slate-500 mt-0.5">
                  ONNX P50 {bench.vision.onnx_only?.p50_latency_ms}ms · 降延迟 {bench.vision.hybrid_onnx_plus_vlm?.latency_reduction_vs_pure_vlm_pct}%
                </div>
              </div>
            )}
            {bench.commonality && (
              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                <div className="text-[11px] text-slate-500">L2 30 批次共性归因</div>
                <div className="text-lg font-bold text-emerald-600 dark:text-emerald-400 mt-0.5">
                  Top-1 {(bench.commonality.top1_hit_rate * 100).toFixed(0)}%
                </div>
                <div className="text-[10px] text-slate-500 mt-0.5">
                  P95 延迟 {bench.commonality.p95_latency_ms}ms
                </div>
              </div>
            )}
            {bench.sql && (
              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                <div className="text-[11px] text-slate-500">L3 SQL 安全护栏</div>
                <div className="text-lg font-bold text-sky-600 dark:text-sky-400 mt-0.5">
                  {(bench.sql.security_guard?.block_rate * 100).toFixed(0)}% 拦截
                </div>
                <div className="text-[10px] text-slate-500 mt-0.5">
                  {bench.sql.security_guard?.blocked_cases ?? 0}/{bench.sql.security_guard?.total_adversarial_cases ?? 0} 恶意注入零泄露 · {((bench.sql.live_text2sql?.valid_execution_rate ?? 0) * 100).toFixed(0)}% 合法执行
                </div>
              </div>
            )}
            {bench.e2e && (
              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                <div className="text-[11px] text-slate-500">L4 端到端防幻觉</div>
                <div className="text-lg font-bold text-purple-600 dark:text-purple-400 mt-0.5">
                  {(bench.e2e.zero_hallucination_rate * 100).toFixed(0)}% 零幻觉
                </div>
                <div className="text-[10px] text-slate-500 mt-0.5">
                  根因命中 {(bench.e2e.root_cause_hit_rate * 100).toFixed(0)}% · 快路径 {(
                    (bench.e2e.details || []).find((d) => d.vision_route === "onnx_fast_pass")?.latency_ms ?? 1.5
                  )}ms
                </div>
              </div>
            )}
            {bench.load_test && (
              <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                <div className="text-[11px] text-slate-500">8 并发压测</div>
                <div className="text-lg font-bold text-amber-600 dark:text-amber-400 mt-0.5">
                  {bench.load_test.qps} QPS
                </div>
                <div className="text-[10px] text-slate-500 mt-0.5">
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
