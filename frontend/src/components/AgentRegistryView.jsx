import React, { useEffect, useState } from "react";
import { BarChart3, Blocks, CheckCircle2, Plug, RefreshCw, Server } from "lucide-react";

const STATUS_STYLE = {
  online: "bg-emerald-100 text-emerald-800 border-emerald-300 dark:bg-emerald-500/20 dark:text-emerald-300 dark:border-emerald-500/40",
  pluggable: "bg-slate-100 text-slate-600 border-slate-300 dark:bg-slate-800 dark:text-slate-400 dark:border-slate-700",
  offline: "bg-red-100 text-red-800 border-red-300 dark:bg-red-500/20 dark:text-red-300 dark:border-red-500/40",
  degraded: "bg-amber-100 text-amber-800 border-amber-300 dark:bg-amber-500/20 dark:text-amber-300 dark:border-amber-500/40",
};

export default function AgentRegistryView({ hub, loading, onRefresh, onSelectAgent, active }) {
  const [bench, setBench] = useState(null);

  useEffect(() => {
    if (!active || bench) return;
    fetch("/api/hub/benchmarks")
      .then((r) => r.json())
      .then(setBench)
      .catch(() => {});
  }, [active, bench]);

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
          onClick={onRefresh}
          disabled={loading}
          className="px-3 py-1.5 rounded-lg bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 text-xs text-slate-800 dark:text-slate-200 font-medium flex items-center gap-1.5 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-50 disabled:cursor-not-allowed"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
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
                    onClick={() => onSelectAgent("yms")}
                    className="px-3 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold"
                  >
                    进入 YMS 工作台
                  </button>
                )}
                {ag.id === "fdc-agent" && (
                  <button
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
