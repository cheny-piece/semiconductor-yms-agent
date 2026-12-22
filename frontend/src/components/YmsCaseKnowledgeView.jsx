import React, { useEffect, useState } from "react";
import {
  ArchiveRestore,
  Ban,
  BookOpen,
  ChevronDown,
  ChevronRight,
  Clock,
  RefreshCw,
  Search,
  Settings,
  ShieldAlert,
} from "lucide-react";

const KB_QUICK_TAGS = ["Edge-Ring", "Scratch", "Center", "Donut", "聚焦环"];

export default function YmsCaseKnowledgeView({ casesData, onRefreshCases }) {
  const [caseTab, setCaseTab] = useState("active");
  const [caseFilter, setCaseFilter] = useState("");
  const [expandedId, setExpandedId] = useState(null);
  const [revokeTarget, setRevokeTarget] = useState(null);
  const [revokeReason, setRevokeReason] = useState("误操作沉淀或工艺已变更");
  const [actionBusy, setActionBusy] = useState(false);
  const [actionMsg, setActionMsg] = useState({ text: "", isError: false });

  const [kbQuery, setKbQuery] = useState("Edge-Ring 聚焦环");
  const [kbHits, setKbHits] = useState([]);
  const [kbLoading, setKbLoading] = useState(false);
  const [kbSearched, setKbSearched] = useState(false);

  const [recentAnalyses, setRecentAnalyses] = useState([]);

  const loadKb = async (q = "") => {
    setKbLoading(true);
    setKbSearched(true);
    try {
      const r = await fetch(`/api/yms/knowledge/search?q=${encodeURIComponent(q)}&top_k=5`);
      if (r.ok) {
        const d = await r.json();
        setKbHits(d.results || []);
      }
    } finally {
      setKbLoading(false);
    }
  };

  const loadRecentAnalyses = async () => {
    try {
      const r = await fetch("/api/yms/analyses?limit=8");
      if (r.ok) {
        const d = await r.json();
        setRecentAnalyses(d.analyses || []);
      }
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadRecentAnalyses();
  }, []);

  const allCases = casesData?.cases || [];
  const activeCases = allCases.filter((c) => (c.status || "active") === "active");
  const revokedCases = allCases.filter((c) => c.status === "revoked");
  const visibleCases = (caseTab === "active" ? activeCases : revokedCases).filter((c) => {
    if (!caseFilter.trim()) return true;
    const kw = caseFilter.trim().toLowerCase();
    return (
      String(c.case_id || "").toLowerCase().includes(kw) ||
      String(c.defect_pattern || "").toLowerCase().includes(kw) ||
      String(c.root_tool || "").toLowerCase().includes(kw) ||
      String(c.summary || "").toLowerCase().includes(kw)
    );
  });

  const handleRevoke = async (caseId) => {
    setActionBusy(true);
    setActionMsg({ text: "", isError: false });
    try {
      const r = await fetch(`/api/yms/cases/${caseId}/revoke`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reason: revokeReason.trim() || "误操作或结论已过时" }),
      });
      if (r.ok) {
        setActionMsg({
          text: `已作废案例 ${caseId}，该案例已即时退出 YMS Agent 召回索引（保留审计记录，可随时恢复）。`,
          isError: false,
        });
        setRevokeTarget(null);
        await onRefreshCases();
        if (kbSearched) await loadKb(kbQuery);
      } else {
        setActionMsg({ text: `作废失败：HTTP ${r.status}`, isError: true });
      }
    } finally {
      setActionBusy(false);
    }
  };

  const handleRestore = async (caseId) => {
    setActionBusy(true);
    setActionMsg({ text: "", isError: false });
    try {
      const r = await fetch(`/api/yms/cases/${caseId}/restore`, { method: "POST" });
      if (r.ok) {
        setActionMsg({
          text: `已恢复案例 ${caseId} 为生效状态，可重新参与 YMS Agent 检索召回。`,
          isError: false,
        });
        await onRefreshCases();
        if (kbSearched) await loadKb(kbQuery);
      } else {
        setActionMsg({ text: `恢复失败：HTTP ${r.status}`, isError: true });
      }
    } finally {
      setActionBusy(false);
    }
  };

  return (
    <div className="p-5 max-w-[1500px] w-full mx-auto grid grid-cols-1 lg:grid-cols-12 gap-5">
      {/* Left 7 cols: Knowledge Search (top) + Case Memory Governance (bottom) — identical to FDC */}
      <section className="lg:col-span-7 space-y-4">
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-bold text-slate-800 dark:text-slate-100 flex items-center gap-1.5">
              <Search className="w-4 h-4 text-indigo-500" />
              YMS 工艺知识库检索（机理手册 + 生效案例）
            </h3>
            <div className="flex flex-wrap items-center gap-1">
              {KB_QUICK_TAGS.map((tag) => (
                <button
                  key={tag}
                  onClick={() => {
                    setKbQuery(tag);
                    loadKb(tag);
                  }}
                  className="px-2 py-0.5 rounded-full bg-slate-100 hover:bg-indigo-100 dark:bg-slate-800 dark:hover:bg-indigo-500/20 text-[10px] text-slate-600 dark:text-slate-300"
                >
                  {tag}
                </button>
              ))}
            </div>
          </div>
          <div className="flex gap-2">
            <input
              id="yms-kb-search"
              name="yms-kb-search"
              value={kbQuery}
              onChange={(e) => setKbQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && loadKb(kbQuery)}
              placeholder="输入缺陷模式或工艺关键词（如 Edge-Ring 聚焦环 Scratch）"
              className="flex-1 bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-1.5 text-xs"
            />
            <button
              onClick={() => loadKb(kbQuery)}
              disabled={kbLoading}
              className="px-3.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold disabled:opacity-50"
            >
              检索
            </button>
          </div>
          {kbSearched && !kbLoading && kbHits.length === 0 && (
            <div className="p-3 rounded-lg border border-dashed border-slate-300 dark:border-slate-700 text-xs text-slate-500 text-center">
              未检索到与「{kbQuery.trim() || "当前条件"}」相关的工艺机理手册或生效案例。
            </div>
          )}
          {kbHits.length > 0 && (
            <div className="space-y-2 max-h-[280px] overflow-y-auto pr-1">
              {kbHits.map((h, idx) => (
                <div key={idx} className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 text-xs space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-800 dark:text-slate-100">{h.title}</span>
                    <span
                      className={`font-mono text-[10px] px-1.5 py-0.5 rounded shrink-0 ${
                        h.source === "verified_case_memory"
                          ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-300"
                          : "bg-indigo-100 text-indigo-800 dark:bg-indigo-500/20 dark:text-indigo-300"
                      }`}
                    >
                      {h.evidence_id}
                    </span>
                  </div>
                  <p className="text-slate-600 dark:text-slate-400 leading-relaxed">{h.mechanism}</p>
                  {h.wat_signature && (
                    <div className="text-[11px] text-sky-700 dark:text-sky-300">WAT/特征：{h.wat_signature}</div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-bold text-slate-800 dark:text-slate-100 flex items-center gap-1.5">
              <BookOpen className="w-4 h-4 text-emerald-500" />
              YMS Case Memory 案例库治理（去重合并 · 软删除防记忆污染）
            </h3>
            <div className="flex items-center gap-1.5">
              <button
                onClick={() => setCaseTab("active")}
                className={`px-2.5 py-0.5 rounded-lg text-[11px] font-semibold transition ${
                  caseTab === "active"
                    ? "bg-emerald-600 text-white"
                    : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300"
                }`}
              >
                生效中 ({activeCases.length})
              </button>
              <button
                onClick={() => setCaseTab("revoked")}
                className={`px-2.5 py-0.5 rounded-lg text-[11px] font-semibold transition ${
                  caseTab === "revoked"
                    ? "bg-slate-700 text-white dark:bg-slate-600"
                    : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300"
                }`}
              >
                已作废 ({revokedCases.length})
              </button>
              <button
                onClick={() => {
                  onRefreshCases();
                  loadRecentAnalyses();
                }}
                className="px-2 py-0.5 rounded-lg border border-slate-300 dark:border-slate-700 text-[11px] text-slate-600 dark:text-slate-300 flex items-center gap-1 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <RefreshCw className="w-3 h-3" />
                刷新
              </button>
            </div>
          </div>

          <input
            id="yms-case-filter"
            name="yms-case-filter"
            value={caseFilter}
            onChange={(e) => setCaseFilter(e.target.value)}
            placeholder="按案例号 / 缺陷模式 / 机台筛选..."
            className="w-full bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-1.5 text-xs"
          />

          {actionMsg.text && (
            <div
              className={`p-2.5 rounded-lg border text-xs ${
                actionMsg.isError
                  ? "bg-red-50 dark:bg-red-950/40 border-red-300 dark:border-red-500/40 text-red-700 dark:text-red-200"
                  : "bg-indigo-50 dark:bg-indigo-950/40 border-indigo-200 dark:border-indigo-500/30 text-indigo-800 dark:text-indigo-200"
              }`}
            >
              {actionMsg.text}
            </div>
          )}

          {visibleCases.length === 0 ? (
            <div className="p-6 text-center text-xs text-slate-500 border border-dashed border-slate-300 dark:border-slate-700 rounded-lg">
              {caseFilter.trim()
                ? `没有匹配「${caseFilter.trim()}」的案例，请清空筛选词查看全部。`
                : caseTab === "active"
                ? "暂无生效中的沉淀案例，可在「良率归因工作台」确认归因后自动沉淀（同机台同缺陷自动去重合并）。"
                : "暂无已作废案例。"}
            </div>
          ) : (
            <div className="space-y-2.5">
              {visibleCases.map((c) => {
                const isExpanded = expandedId === c.case_id;
                const isRevoked = c.status === "revoked";
                return (
                  <div
                    key={c.case_id}
                    className={`p-3 rounded-lg border text-xs transition ${
                      isRevoked
                        ? "bg-slate-100/70 dark:bg-slate-950/60 border-slate-300 dark:border-slate-800 opacity-85"
                        : "bg-slate-50 dark:bg-slate-950 border-slate-200 dark:border-slate-800"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-mono font-bold text-indigo-700 dark:text-indigo-300">{c.case_id}</span>
                        <span className="px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 dark:bg-amber-500/20 dark:text-amber-300 font-medium text-[11px]">
                          {c.defect_pattern}
                        </span>
                        {c.root_tool && (
                          <span className="font-mono text-[11px] text-slate-600 dark:text-slate-300">
                            {c.root_step} / {c.root_tool} {c.root_chamber}
                          </span>
                        )}
                        {(c.hit_count || 1) > 1 && (
                          <span className="px-1.5 py-0.5 rounded-full bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-300 text-[10px] font-semibold">
                            合并命中 {c.hit_count} 次
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-1.5">
                        <button
                          onClick={() => setExpandedId(isExpanded ? null : c.case_id)}
                          className="px-2 py-0.5 rounded border border-slate-300 dark:border-slate-700 text-[11px] text-slate-600 dark:text-slate-300 flex items-center gap-0.5"
                        >
                          {isExpanded ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
                          {isExpanded ? "收起" : "全文"}
                        </button>
                        {!isRevoked ? (
                          <button
                            onClick={() => {
                              setRevokeTarget(revokeTarget === c.case_id ? null : c.case_id);
                              setRevokeReason("误操作沉淀或工艺已变更");
                            }}
                            disabled={actionBusy}
                            className="px-2 py-0.5 rounded border border-red-300 dark:border-red-500/40 bg-red-50 dark:bg-red-950/30 text-red-700 dark:text-red-300 text-[11px] font-medium flex items-center gap-1 hover:bg-red-100 dark:hover:bg-red-900/40"
                          >
                            <Ban className="w-3 h-3" />
                            作废下线
                          </button>
                        ) : (
                          <button
                            onClick={() => handleRestore(c.case_id)}
                            disabled={actionBusy}
                            className="px-2 py-0.5 rounded border border-emerald-300 dark:border-emerald-500/40 bg-emerald-50 dark:bg-emerald-950/30 text-emerald-700 dark:text-emerald-300 text-[11px] font-medium flex items-center gap-1 hover:bg-emerald-100"
                          >
                            <ArchiveRestore className="w-3 h-3" />
                            恢复生效
                          </button>
                        )}
                      </div>
                    </div>

                    <p className={`mt-1.5 leading-relaxed ${isRevoked ? "line-through text-slate-500" : "text-slate-700 dark:text-slate-300"} ${isExpanded ? "" : "line-clamp-3"}`}>
                      {c.summary}
                    </p>

                    {isRevoked && c.revoked_reason && (
                      <div className="mt-1.5 text-[11px] text-red-700 dark:text-red-300 flex items-center gap-1">
                        <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                        作废原因：{c.revoked_reason}（{String(c.revoked_at || "").slice(0, 16).replace("T", " ")}）
                      </div>
                    )}

                    {isExpanded && (
                      <div className="mt-2 pt-2 border-t border-slate-200 dark:border-slate-800 space-y-1 text-[11px] text-slate-600 dark:text-slate-400">
                        <div>
                          <span className="font-semibold text-slate-700 dark:text-slate-200">D5 纠正措施：</span>
                          {c.corrective_action}
                        </div>
                        <div className="font-mono text-[10px] text-slate-400">
                          来源分析 ID: {c.analysis_id} · 沉淀时间: {String(c.created_at || "").slice(0, 19).replace("T", " ")}
                        </div>
                      </div>
                    )}

                    {revokeTarget === c.case_id && !isRevoked && (
                      <div className="mt-2.5 pt-2.5 border-t border-red-200 dark:border-red-900/50 flex flex-wrap items-center gap-2">
                        <input
                          value={revokeReason}
                          onChange={(e) => setRevokeReason(e.target.value)}
                          placeholder="输入作废原因（保留审计留痕）"
                          className="flex-1 min-w-[200px] bg-white dark:bg-slate-900 border border-red-300 dark:border-red-700 rounded px-2.5 py-1 text-xs"
                        />
                        <button
                          onClick={() => handleRevoke(c.case_id)}
                          disabled={actionBusy}
                          className="px-3 py-1 rounded bg-red-600 hover:bg-red-500 text-white text-xs font-semibold disabled:opacity-50"
                        >
                          确认作废
                        </button>
                        <button
                          onClick={() => setRevokeTarget(null)}
                          className="px-2 py-1 rounded text-xs text-slate-500 hover:bg-slate-200 dark:hover:bg-slate-800"
                        >
                          取消
                        </button>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </section>

      {/* Right 5 cols: Routing Thresholds (top) + Audit Records (bottom) — identical to FDC */}
      <section className="lg:col-span-5 space-y-4">
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-3">
          <h3 className="text-xs font-bold text-slate-800 dark:text-slate-100 flex items-center gap-1.5">
            <Settings className="w-4 h-4 text-amber-500" />
            YMS 视觉路由与共性判定参数（WM-811K）
          </h3>
          <div className="grid grid-cols-2 gap-2 text-xs font-mono">
            <div className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
              ONNX 置信度线: <span className="font-bold">0.78</span>
            </div>
            <div className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
              Top1-Top2 差值: <span className="font-bold">0.18</span>
            </div>
            <div className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
              0-Token 快路径: <span className="font-bold">≥ 96%</span>
            </div>
            <div className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
              Fisher 共性显著: <span className="font-bold">p &lt; 0.05</span>
            </div>
          </div>
          <p className="text-[11px] text-slate-500 dark:text-slate-400">
            低于置信度阈值或复合缺陷时自动升级调用智谱 <span className="font-mono">glm-4v-flash</span> 复核；正常高良率片走 0-Token 本地快路径。
          </p>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-2.5">
          <h3 className="text-xs font-bold text-slate-800 dark:text-slate-100 flex items-center gap-1.5">
            <Clock className="w-4 h-4 text-sky-500" />
            最近归因审计记录（{recentAnalyses.length} 条）
          </h3>
          {recentAnalyses.length === 0 ? (
            <p className="text-xs text-slate-500">暂无历史归因记录。</p>
          ) : (
            <div className="space-y-1.5 text-xs">
              {recentAnalyses.map((a) => (
                <div
                  key={a.analysis_id}
                  className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex items-center justify-between gap-2"
                >
                  <div className="truncate">
                    <span className="font-mono font-semibold text-slate-800 dark:text-slate-200">{a.wafer_id}</span>
                    <span className="ml-1.5 text-slate-500">{a.final_pattern}</span>
                    <span className="ml-2 font-mono text-[10px] text-slate-400">
                      {String(a.created_at || "").slice(5, 16).replace("T", " ")}
                    </span>
                  </div>
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] font-semibold shrink-0 ${
                      a.status === "confirmed"
                        ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-300"
                        : a.status === "rejected"
                        ? "bg-red-100 text-red-700 dark:bg-red-500/20 dark:text-red-300"
                        : "bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-300"
                    }`}
                  >
                    {a.status === "confirmed" ? "已确认" : a.status === "rejected" ? "已驳回" : "待复核"}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
