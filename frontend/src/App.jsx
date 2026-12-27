import React, { useEffect, useState, useRef } from "react";
import {
  Activity,
  Blocks,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  Download,
  ExternalLink,
  Eye,
  FileCode2,
  Link2,
  MessageSquare,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Play,
  ShieldCheck,
  Sparkles,
  Square,
  Sun,
  Upload,
  Waves,
  XCircle,
  Zap,
} from "lucide-react";
import WaferMapCanvas from "./components/WaferMapCanvas.jsx";
import FdcDrawer from "./components/FdcDrawer.jsx";
import AgentRegistryView from "./components/AgentRegistryView.jsx";
import FdcWorkbenchView from "./components/FdcWorkbenchView.jsx";
import YmsCaseKnowledgeView from "./components/YmsCaseKnowledgeView.jsx";
import { parseWaferCsvLocal } from "./utils/waferCsv.js";
import { InlineBoldText } from "./utils/formatText.jsx";
import {
  extractReplayFromTrace,
  extractWaferMapFromTrace,
  extractWaferRoutingFromTrace,
} from "./utils/traceReplay.js";
import { readHttpError } from "./utils/httpError.js";
import { persistTheme, readStoredTheme } from "./utils/theme.js";
import { readSseStream } from "./utils/sse.js";
import { resolveNextTabIndex } from "./utils/tablistNav.js";
import {
  FOCUSABLE_SELECTOR,
  getNavItemAccessibleLabel,
  getNextFocusTrapIndex,
  resolveMobileDrawerCloseFocusTarget,
} from "./utils/focusTrap.js";
import { extractSimilarWaferMatches, formatToolCallSummary } from "./utils/toolCallSummary.js";
import { shouldHoldPendingWafer } from "./utils/analysisLocate.js";
import { resolveNextSelectedWaferId } from "./utils/analysisLocate.js";
import {
  buildCaseGovernanceSyncFeedback,
  buildReplayReviewFeedback,
} from "./utils/caseFeedback.js";

const ROUTE_BADGE = {
  onnx_fast_pass: {
    text: "0-Token 快路径 (ONNX)",
    cls: "bg-emerald-100 text-emerald-800 border-emerald-300 dark:bg-emerald-500/20 dark:text-emerald-300 dark:border-emerald-500/40",
  },
  onnx_only: {
    text: "ONNX 本地初筛直出",
    cls: "bg-sky-100 text-sky-800 border-sky-300 dark:bg-sky-500/20 dark:text-sky-300 dark:border-sky-500/40",
  },
  vlm_reviewed: {
    text: "ONNX + VLM 视觉复核",
    cls: "bg-purple-100 text-purple-800 border-purple-300 dark:bg-purple-500/20 dark:text-purple-300 dark:border-purple-500/40",
  },
  text_fallback: {
    text: "ONNX + 空间特征降级",
    cls: "bg-amber-100 text-amber-800 border-amber-300 dark:bg-amber-500/20 dark:text-amber-300 dark:border-amber-500/40",
  },
};

const SEVERITY_BADGE = {
  normal: "bg-emerald-100 text-emerald-800 border-emerald-300 dark:bg-emerald-500/20 dark:text-emerald-300 dark:border-emerald-500/40",
  medium: "bg-amber-100 text-amber-800 border-amber-300 dark:bg-amber-500/20 dark:text-amber-300 dark:border-amber-500/40",
  high: "bg-orange-100 text-orange-800 border-orange-300 dark:bg-orange-500/20 dark:text-orange-300 dark:border-orange-500/40",
  critical: "bg-red-100 text-red-800 border-red-300 dark:bg-red-500/20 dark:text-red-300 dark:border-red-500/40",
};

const SEVERITY_ZH = {
  normal: "正常",
  medium: "中风险",
  high: "高风险",
  critical: "严重告警",
};

const REVIEW_STATUS_ZH = {
  pending_review: "待人工复核",
  confirmed: "已确认并沉淀",
  rejected: "已驳回标注",
  fast_pass: "0-Token 已放行",
};

const DEFAULT_MAPPED_FDC_TOOLS = ["ETCH-03", "ETCH-02"];

const QUICK_DEMOS = [
  {
    label: "① 边缘环异常 (YMS+FDC联动)",
    lotId: "LOT-202612-01",
    waferId: "LOT-202612-01-W01",
    desc: "ONNX初筛 + Fisher命中刻蚀腔室 + SQL下钻 + 跨服务调 FDC 拿 FDC-01 波形证据",
    accent: "border-indigo-300 bg-indigo-50 text-indigo-800 hover:bg-indigo-100 dark:border-indigo-500/40 dark:bg-indigo-500/15 dark:text-indigo-200 dark:hover:bg-indigo-500/25",
  },
  {
    label: "② 复合缺陷 (触发VLM看图)",
    lotId: "LOT-202612-05",
    waferId: "LOT-202612-05-W01",
    desc: "边缘环+划痕叠加，自动路由至智谱 GLM-4V-Flash 视觉复核",
    accent: "border-purple-300 bg-purple-50 text-purple-800 hover:bg-purple-100 dark:border-purple-500/40 dark:bg-purple-500/15 dark:text-purple-200 dark:hover:bg-purple-500/25",
  },
  {
    label: "③ 正常晶圆 (0-Token快路径)",
    lotId: "LOT-202612-06",
    waferId: "LOT-202612-06-W01",
    desc: "良率 >96%，本地ONNX毫秒级直接放行，0 Token 消耗",
    accent: "border-emerald-300 bg-emerald-50 text-emerald-800 hover:bg-emerald-100 dark:border-emerald-500/40 dark:bg-emerald-500/15 dark:text-emerald-200 dark:hover:bg-emerald-500/25",
  },
];

function ToolCallCard({ tc }) {
  const [expanded, setExpanded] = useState(false);
  const res = tc.result || {};
  const isSql = tc.tool === "run_readonly_sql";
  const isSimilar = tc.tool === "find_similar_wafers";
  const rows = isSql && Array.isArray(res.rows) ? res.rows : [];
  const cols = rows.length ? Object.keys(rows[0]) : [];
  const similarMatches = isSimilar ? extractSimilarWaferMatches(res) : [];

  const summaryText = () => formatToolCallSummary(tc);

  return (
    <div className="bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded-lg p-3 text-xs">
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="flex items-center gap-1.5 font-mono font-semibold text-sky-700 dark:text-sky-300 text-left rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        >
          {expanded ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
          Step {tc.step} · {tc.tool}
        </button>
        <div className="flex items-center gap-1.5">
          {tc.elapsed_ms != null && <span className="text-[10px] text-slate-600 dark:text-slate-400 font-mono">{tc.elapsed_ms}ms</span>}
          {res.evidence_id && (
            <span
              className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-medium ${
                String(res.evidence_id).startsWith("FDC-")
                  ? "bg-sky-100 text-sky-800 dark:bg-sky-500/20 dark:text-sky-300"
                  : "bg-indigo-100 text-indigo-800 dark:bg-indigo-500/20 dark:text-indigo-300"
              }`}
            >
              {res.evidence_id}
            </span>
          )}
        </div>
      </div>

      {isSql && tc.arguments?.sql && (
        <pre className="bg-slate-100 text-emerald-800 border border-slate-200 dark:bg-slate-900 dark:text-emerald-300 dark:border-slate-800 rounded p-2 text-[11px] font-mono whitespace-pre-wrap break-all my-1.5">
          {tc.arguments.sql}
        </pre>
      )}

      <div className="text-[11px] text-slate-600 dark:text-slate-400 mt-1">{summaryText()}</div>

      {expanded && (
        <div className="mt-2 pt-2 border-t border-slate-200 dark:border-slate-800">
          {isSql && rows.length > 0 ? (
            <div className="overflow-x-auto max-h-40">
              <table className="w-full text-[11px] text-left font-mono">
                <thead className="text-slate-600 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800">
                  <tr>
                    {cols.map((c) => (
                      <th key={c} className="py-1 pr-2">{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/60">
                  {rows.slice(0, 8).map((r, ri) => (
                    <tr key={ri}>
                      {cols.map((c) => (
                        <td key={c} className="py-1 pr-2 text-slate-700 dark:text-slate-300">{String(r[c] ?? "")}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : isSimilar && similarMatches.length > 0 ? (
            <div className="overflow-x-auto max-h-40">
              <table className="w-full text-[11px] text-left font-mono">
                <thead className="text-slate-600 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800">
                  <tr>
                    <th className="py-1 pr-2">晶圆</th>
                    <th className="py-1 pr-2">模式</th>
                    <th className="py-1 pr-2 text-right">良率</th>
                    <th className="py-1 text-right">相似度</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/60">
                  {similarMatches.slice(0, 8).map((m, mi) => (
                    <tr key={m.wafer_id || mi}>
                      <td className="py-1 pr-2 text-slate-800 dark:text-slate-200">{m.wafer_id || "-"}</td>
                      <td className="py-1 pr-2 text-slate-700 dark:text-slate-300">{m.pattern || m.true_pattern || "-"}</td>
                      <td className="py-1 pr-2 text-right text-slate-700 dark:text-slate-300">
                        {m.yield_pct != null ? `${m.yield_pct}%` : "--"}
                      </td>
                      <td className="py-1 text-right text-indigo-700 dark:text-indigo-300">
                        {m.similarity != null ? Number(m.similarity).toFixed(3) : "--"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <pre className="text-[11px] font-mono text-slate-600 dark:text-slate-400 whitespace-pre-wrap break-all max-h-48 overflow-y-auto">
              {JSON.stringify(res, null, 2)}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [theme, setTheme] = useState(() => readStoredTheme());
  const isDark = theme === "dark";
  const [activeView, setActiveView] = useState("yms");
  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth >= 768 : true
  );
  const [isMobileViewport, setIsMobileViewport] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth < 768 : false
  );
  const [fdcDrawerTarget, setFdcDrawerTarget] = useState(null);
  const [fdcTargetWaferId, setFdcTargetWaferId] = useState("");
  const [fdcJumpSeq, setFdcJumpSeq] = useState(0);
  const [workbenchReviewSync, setWorkbenchReviewSync] = useState(null);

  const [health, setHealth] = useState(null);
  const [hubSummary, setHubSummary] = useState(null);
  const [hubLoading, setHubLoading] = useState(false);
  const [hubError, setHubError] = useState("");
  const [catalogError, setCatalogError] = useState("");
  const [catalogReloadTick, setCatalogReloadTick] = useState(0);
  const [lots, setLots] = useState([]);
  const [selectedLot, setSelectedLot] = useState("");
  const [wafers, setWafers] = useState([]);
  const [selectedWaferId, setSelectedWaferId] = useState("");
  const [waferReloadTick, setWaferReloadTick] = useState(0);
  const [waferDetail, setWaferDetail] = useState(null);
  const [forceDeep, setForceDeep] = useState(false);
  const [showAllOnnx, setShowAllOnnx] = useState(false);

  const [running, setRunning] = useState(false);
  const [stageMsg, setStageMsg] = useState("");
  const [classifyData, setClassifyData] = useState(null);
  const [vlmData, setVlmData] = useState(null);
  const [commonalityData, setCommonalityData] = useState(null);
  const [replayedRouting, setReplayedRouting] = useState([]);
  const [toolCalls, setToolCalls] = useState([]);
  const [verifyEvents, setVerifyEvents] = useState([]);
  const [doneData, setDoneData] = useState(null);
  const [errorMsg, setErrorMsg] = useState("");

  const [ymsFollowupInput, setYmsFollowupInput] = useState("");
  const [ymsFollowups, setYmsFollowups] = useState([]);
  const [ymsFollowupBusy, setYmsFollowupBusy] = useState(false);

  const [reviewStatus, setReviewStatus] = useState("");
  const [reviewBusy, setReviewBusy] = useState(false);
  const [reviewFeedback, setReviewFeedback] = useState({ text: "", caseId: null, isRejected: false });
  const [rejectReason, setRejectReason] = useState("视觉误判");
  const [showRejectBox, setShowRejectBox] = useState(false);
  const [casesData, setCasesData] = useState({ cases: [], active_count: 0, revoked_count: 0 });
  const [casesError, setCasesError] = useState("");
  const [focusCaseTarget, setFocusCaseTarget] = useState(null);
  const [ymsSubTab, setYmsSubTab] = useState("diagnose");

  const fileInputRef = useRef(null);
  const mobileMenuBtnRef = useRef(null);
  const viewHeadingRef = useRef(null);
  const asideDrawerRef = useRef(null);
  const asideToggleBtnRef = useRef(null);
  const ymsTabRefs = useRef([]);
  const pendingWaferRef = useRef(null);
  const pendingCsvRollbackRef = useRef(null);
  const rejectTriggerRef = useRef(null);
  const rejectSelectRef = useRef(null);
  const abortRef = useRef(null);
  const replayAbortRef = useRef(null);
  const waferDetailAbortRef = useRef(null);
  const followupAbortRef = useRef(null);
  const reviewAbortRef = useRef(null);
  const hubAbortRef = useRef(null);
  const casesAbortRef = useRef(null);
  const ymsFollowupBusyRef = useRef(false);
  const reviewBusyRef = useRef(false);
  const doneDataRef = useRef(null);
  doneDataRef.current = doneData;
  const lotsRef = useRef([]);
  lotsRef.current = lots;
  const selectedLotRef = useRef("");
  selectedLotRef.current = selectedLot;
  const selectedWaferIdRef = useRef("");
  selectedWaferIdRef.current = selectedWaferId;
  const waferDetailRef = useRef(null);
  waferDetailRef.current = waferDetail;
  const casesDataRef = useRef({ cases: [], active_count: 0, revoked_count: 0 });
  casesDataRef.current = casesData;
  const wafersRef = useRef([]);
  wafersRef.current = wafers;
  const focusCaseSeqRef = useRef(0);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      replayAbortRef.current?.abort();
      waferDetailAbortRef.current?.abort();
      followupAbortRef.current?.abort();
      reviewAbortRef.current?.abort();
      hubAbortRef.current?.abort();
      casesAbortRef.current?.abort();
      pendingCsvRollbackRef.current = null;
    };
  }, []);

  const fdcUrl = `${window.location.protocol}//${window.location.hostname}:8001`;

  useEffect(() => {
    const root = document.documentElement;
    if (isDark) root.classList.add("dark");
    else root.classList.remove("dark");
    persistTheme(theme);
  }, [theme, isDark]);

  const ymsDiagnoseActive = activeView === "yms" && ymsSubTab === "diagnose";
  const mobileDrawerOpen = isMobileViewport && sidebarOpen;
  const modalOverlayOpen = Boolean(fdcDrawerTarget || mobileDrawerOpen);

  const closeMobileDrawer = (focusReason = false) => {
    setSidebarOpen(false);
    const targetKind =
      focusReason === "heading" || focusReason === "trigger"
        ? focusReason
        : resolveMobileDrawerCloseFocusTarget(focusReason);
    if (targetKind !== "none") {
      window.setTimeout(() => {
        const primaryEl = targetKind === "heading" ? viewHeadingRef.current : mobileMenuBtnRef.current;
        const fallbackEl = targetKind === "heading" ? mobileMenuBtnRef.current : null;
        const focusEl =
          primaryEl && primaryEl.isConnected && primaryEl.getClientRects().length > 0
            ? primaryEl
            : fallbackEl && fallbackEl.isConnected && fallbackEl.getClientRects().length > 0
            ? fallbackEl
            : null;
        if (focusEl && typeof focusEl.focus === "function") {
          focusEl.focus({ preventScroll: true });
        }
      }, 0);
    }
  };

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return undefined;
    const mq = window.matchMedia("(max-width: 767px)");
    const syncSidebar = (matches) => {
      setIsMobileViewport(matches);
      if (matches) setSidebarOpen(false);
    };
    syncSidebar(mq.matches);
    const onChange = (e) => syncSidebar(e.matches);
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", onChange);
      return () => mq.removeEventListener("change", onChange);
    }
    mq.addListener(onChange);
    return () => mq.removeListener(onChange);
  }, []);

  useEffect(() => {
    if (!mobileDrawerOpen || fdcDrawerTarget) return undefined;
    const focusTimer = window.setTimeout(() => {
      if (asideToggleBtnRef.current && typeof asideToggleBtnRef.current.focus === "function") {
        asideToggleBtnRef.current.focus({ preventScroll: true });
      } else if (asideDrawerRef.current && typeof asideDrawerRef.current.focus === "function") {
        asideDrawerRef.current.focus({ preventScroll: true });
      }
    }, 0);
    const onKeyDown = (e) => {
      if (e.key === "Escape" && !e.isComposing) {
        e.preventDefault();
        closeMobileDrawer(true);
        return;
      }
      const container = asideDrawerRef.current;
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
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.clearTimeout(focusTimer);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [mobileDrawerOpen, fdcDrawerTarget]);

  useEffect(() => {
    if (!showRejectBox || !ymsDiagnoseActive || fdcDrawerTarget) return undefined;
    if (mobileDrawerOpen) return undefined;
    const focusTimer = window.setTimeout(() => {
      rejectSelectRef.current?.focus({ preventScroll: true });
    }, 0);
    return () => window.clearTimeout(focusTimer);
  }, [showRejectBox, ymsDiagnoseActive, fdcDrawerTarget, mobileDrawerOpen]);

  useEffect(() => {
    if (!showRejectBox || !ymsDiagnoseActive || fdcDrawerTarget || mobileDrawerOpen) return undefined;
    const onKeyDown = (e) => {
      if (e.key !== "Escape" || e.isComposing) return;
      e.preventDefault();
      setShowRejectBox(false);
      window.setTimeout(() => {
        const btn = rejectTriggerRef.current;
        if (btn && btn.isConnected && btn.getClientRects().length > 0) {
          btn.focus({ preventScroll: true });
        }
      }, 0);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [showRejectBox, ymsDiagnoseActive, fdcDrawerTarget, mobileDrawerOpen]);

  const closeWorkbenchRejectBox = (restoreFocus = false) => {
    setShowRejectBox(false);
    if (restoreFocus) {
      window.setTimeout(() => {
        const btn = rejectTriggerRef.current;
        if (btn && btn.isConnected && btn.getClientRects().length > 0) {
          btn.focus({ preventScroll: true });
        }
      }, 0);
    }
  };

  const refreshHub = () => {
    if (hubAbortRef.current) {
      hubAbortRef.current.abort();
    }
    const controller = new AbortController();
    hubAbortRef.current = controller;
    setHubLoading(true);
    setHubError("");
    fetch("/api/hub/agents", { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok) throw new Error(await readHttpError(r));
        return r.json();
      })
      .then((d) => {
        if (hubAbortRef.current === controller) {
          setHubSummary(d);
          setHubError("");
        }
      })
      .catch((e) => {
        if (e.name !== "AbortError" && hubAbortRef.current === controller) {
          setHubError(`Agent 注册中心状态加载失败：${e.message}`);
        }
      })
      .finally(() => {
        if (hubAbortRef.current === controller) {
          hubAbortRef.current = null;
          setHubLoading(false);
        }
      });
  };

  const refreshCases = () => {
    if (casesAbortRef.current) {
      casesAbortRef.current.abort();
    }
    const controller = new AbortController();
    casesAbortRef.current = controller;
    setCasesError("");
    return fetch("/api/yms/cases?status=all", { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok) throw new Error(await readHttpError(r));
        return r.json();
      })
      .then((d) => {
        if (casesAbortRef.current !== controller) return;
        const list = d.cases || [];
        setCasesError("");
        setCasesData({
          cases: list,
          active_count: d.active_count ?? list.filter((x) => (x.status || "active") === "active").length,
          revoked_count: d.revoked_count ?? list.filter((x) => x.status === "revoked").length,
        });
      })
      .catch((e) => {
        if (e.name !== "AbortError" && casesAbortRef.current === controller) {
          setCasesError(`案例库列表加载失败：${e.message}`);
        }
      })
      .finally(() => {
        if (casesAbortRef.current === controller) {
          casesAbortRef.current = null;
        }
      });
  };

  useEffect(() => {
    const controller = new AbortController();
    fetch("/health", { signal: controller.signal })
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then(setHealth)
      .catch(() => {});
    refreshHub();
    fetch("/api/yms/lots", { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok) throw new Error(await readHttpError(r));
        return r.json();
      })
      .then((d) => {
        if (controller.signal.aborted) return;
        const list = d.lots || [];
        setCatalogError("");
        setLots(list);
        if (list.length) {
          setSelectedLot((prev) =>
            prev && list.some((l) => l.lot_id === prev) ? prev : list[0].lot_id
          );
        }
      })
      .catch((e) => {
        if (e.name !== "AbortError") {
          setCatalogError(`批次列表加载失败：${e.message}`);
        }
      });
    refreshCases();
    return () => controller.abort();
  }, [catalogReloadTick]);

  useEffect(() => {
    if (!selectedLot) return;
    const controller = new AbortController();
    fetch(`/api/yms/lots/${encodeURIComponent(selectedLot)}/wafers`, { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok) throw new Error(await readHttpError(r));
        return r.json();
      })
      .then((d) => {
        if (controller.signal.aborted) return;
        const list = d.wafers || [];
        setCatalogError("");
        setWafers(list);
        const { nextWaferId, consumedPending } = resolveNextSelectedWaferId({
          wafers: list,
          pendingWaferId: pendingWaferRef.current,
          currentWaferId: selectedWaferIdRef.current,
        });
        if (consumedPending) {
          pendingWaferRef.current = null;
        }
        if (nextWaferId) {
          setSelectedWaferId(nextWaferId);
        }
      })
      .catch((e) => {
        if (e.name !== "AbortError") {
          setCatalogError(`批次 ${selectedLot} 晶圆列表加载失败：${e.message}`);
        }
      });
    return () => controller.abort();
  }, [selectedLot, catalogReloadTick]);

  useEffect(() => {
    if (!selectedWaferId) return;
    if (waferDetailAbortRef.current) {
      waferDetailAbortRef.current.abort();
    }
    const controller = new AbortController();
    waferDetailAbortRef.current = controller;
    setWaferDetail((prev) => (prev?.wafer_id === selectedWaferId ? prev : null));
    fetch(`/api/yms/wafers/${encodeURIComponent(selectedWaferId)}`, { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok) throw new Error(await readHttpError(r));
        return r.json();
      })
      .then((d) => {
        if (!controller.signal.aborted && waferDetailAbortRef.current === controller) {
          setCatalogError("");
          setWaferDetail(d);
        }
      })
      .catch((e) => {
        if (e.name !== "AbortError" && !controller.signal.aborted && waferDetailAbortRef.current === controller) {
          setWaferDetail(null);
          setCatalogError(`晶圆 ${selectedWaferId} 详情加载失败：${e.message}`);
        }
      })
      .finally(() => {
        if (waferDetailAbortRef.current === controller) {
          waferDetailAbortRef.current = null;
        }
      });
    return () => {
      controller.abort();
      if (waferDetailAbortRef.current === controller) {
        waferDetailAbortRef.current = null;
      }
    };
  }, [selectedWaferId, waferReloadTick, catalogReloadTick]);

  const resetAnalysis = () => {
    pendingCsvRollbackRef.current = null;
    if (followupAbortRef.current) {
      followupAbortRef.current.abort();
      followupAbortRef.current = null;
    }
    if (reviewAbortRef.current) {
      reviewAbortRef.current.abort();
      reviewAbortRef.current = null;
    }
    ymsFollowupBusyRef.current = false;
    reviewBusyRef.current = false;
    setYmsFollowupBusy(false);
    setReviewBusy(false);
    setStageMsg("");
    setClassifyData(null);
    setVlmData(null);
    setCommonalityData(null);
    setReplayedRouting([]);
    setToolCalls([]);
    setVerifyEvents([]);
    setDoneData(null);
    setErrorMsg("");
    setReviewStatus("");
    setReviewFeedback({ text: "", caseId: null, isRejected: false });
    setShowRejectBox(false);
    setYmsFollowups([]);
    setYmsFollowupInput("");
  };

  const cancelYmsStream = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    if (pendingCsvRollbackRef.current) {
      const rollback = pendingCsvRollbackRef.current;
      pendingCsvRollbackRef.current = null;
      rollback();
    }
    setRunning(false);
    setStageMsg("");
    setErrorMsg("已手动中止当前归因分析。");
  };

  const runStreamAnalysis = async (payload, options = {}) => {
    if (replayAbortRef.current) {
      replayAbortRef.current.abort();
      replayAbortRef.current = null;
    }
    resetAnalysis();
    if (abortRef.current) abortRef.current.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    pendingCsvRollbackRef.current =
      typeof options.onRejected === "function" ? options.onRejected : null;
    const timeoutId = setTimeout(() => controller.abort(), 55000);
    let receivedClassify = false;
    let receivedTerminal = false;
    const rollbackIfUnaccepted = () => {
      if (!receivedClassify) {
        if (pendingCsvRollbackRef.current) {
          const rollback = pendingCsvRollbackRef.current;
          pendingCsvRollbackRef.current = null;
          rollback();
        } else if (typeof options.onRejected === "function") {
          options.onRejected();
        }
      }
    };

    setRunning(true);
    try {
      const resp = await fetch("/api/yms/analyses/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (!resp.ok) {
        throw new Error(await readHttpError(resp));
      }
      await readSseStream(
        resp,
        (eventName, data) => {
          if (abortRef.current !== controller) return;
          if (eventName === "stage") setStageMsg(data.message || "");
          else if (eventName === "classify") {
            receivedClassify = true;
            pendingCsvRollbackRef.current = null;
            setClassifyData(data);
          } else if (eventName === "vlm_review") setVlmData(data);
          else if (eventName === "commonality") setCommonalityData(data);
          else if (eventName === "tool_call") setToolCalls((prev) => [...prev, data]);
          else if (eventName === "verify") setVerifyEvents((prev) => [...prev, data]);
          else if (eventName === "done") {
            receivedClassify = true;
            receivedTerminal = true;
            pendingCsvRollbackRef.current = null;
            setDoneData(data);
            setReviewStatus(data.status || "pending_review");
            setStageMsg("");
          } else if (eventName === "error") {
            receivedTerminal = true;
            rollbackIfUnaccepted();
            setErrorMsg(data.error || "分析流发生错误");
            setStageMsg("");
          }
        },
        () => abortRef.current !== controller
      );
      if (abortRef.current === controller && !receivedTerminal) {
        rollbackIfUnaccepted();
        setErrorMsg("分析流提前中断，未收到完整归因结论，请重试。");
        setStageMsg("");
      }
    } catch (e) {
      if (abortRef.current !== controller) return;
      rollbackIfUnaccepted();
      if (e.name === "AbortError") setErrorMsg("分析请求超时或已中止。");
      else setErrorMsg(String(e.message || e));
      setStageMsg("");
    } finally {
      clearTimeout(timeoutId);
      if (abortRef.current === controller) {
        abortRef.current = null;
        pendingCsvRollbackRef.current = null;
        setRunning(false);
        setStageMsg("");
      }
    }
  };

  const handleLotChange = (nextLot) => {
    pendingWaferRef.current = null;
    if (replayAbortRef.current) {
      replayAbortRef.current.abort();
      replayAbortRef.current = null;
    }
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
      pendingCsvRollbackRef.current = null;
      setRunning(false);
    }
    resetAnalysis();
    setSelectedLot(nextLot);
  };

  const handleWaferChange = (nextWaferId) => {
    pendingWaferRef.current = null;
    if (replayAbortRef.current) {
      replayAbortRef.current.abort();
      replayAbortRef.current = null;
    }
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
      pendingCsvRollbackRef.current = null;
      setRunning(false);
    }
    resetAnalysis();
    setSelectedWaferId(nextWaferId);
  };

  const handleAnalyzeSelected = () => {
    if (!selectedWaferId) return;
    if (
      waferDetail?.lot_id === "CUSTOM_UPLOAD" ||
      waferDetail?.wafer_id !== selectedWaferId ||
      !waferDetail?.wafer_map
    ) {
      setWaferReloadTick((t) => t + 1);
    }
    runStreamAnalysis({ wafer_id: selectedWaferId, force_deep: forceDeep });
  };

  const handleQuickDemo = (demo) => {
    if (running) return;
    setActiveView("yms");
    pendingWaferRef.current = selectedLot !== demo.lotId ? demo.waferId : null;
    if (!wafers.length) pendingWaferRef.current = demo.waferId;
    if (
      shouldHoldPendingWafer({
        targetLotId: demo.lotId,
        targetWaferId: demo.waferId,
        currentLotId: selectedLotRef.current,
        currentWafers: wafersRef.current,
      })
    ) {
      pendingWaferRef.current = demo.waferId;
    }
    if (
      selectedWaferId === demo.waferId &&
      (waferDetail?.lot_id === "CUSTOM_UPLOAD" ||
        waferDetail?.wafer_id !== demo.waferId ||
        !waferDetail?.wafer_map)
    ) {
      setWaferReloadTick((t) => t + 1);
    }
    setSelectedLot(demo.lotId);
    setSelectedWaferId(demo.waferId);
    setForceDeep(false);
    runStreamAnalysis({ wafer_id: demo.waferId, force_deep: false });
  };

  const handleCsvUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 2 * 1024 * 1024) {
      resetAnalysis();
      setErrorMsg("CSV 文件大小超过 2MB 限制，请精简后重试。");
      e.target.value = "";
      return;
    }
    const uploadedWaferId = file.name.replace(/\.csv$/i, "") || "CUSTOM-WAFER";
    const reader = new FileReader();
    reader.onerror = () => {
      resetAnalysis();
      setErrorMsg("读取 CSV 文件失败，请检查文件状态后重试。");
    };
    reader.onload = () => {
      const csvText = String(reader.result || "");
      const parsed = parseWaferCsvLocal(csvText);
      const detailBeforeUpload = waferDetailRef.current;
      const selectedWaferBeforeUpload = selectedWaferIdRef.current;
      const onRejected = () => {
        if (detailBeforeUpload) {
          setWaferDetail(detailBeforeUpload);
        } else {
          setWaferDetail(null);
          if (selectedWaferBeforeUpload && selectedWaferIdRef.current === selectedWaferBeforeUpload) {
            setWaferReloadTick((t) => t + 1);
          }
        }
      };
      if (parsed) {
        if (waferDetailAbortRef.current) {
          waferDetailAbortRef.current.abort();
          waferDetailAbortRef.current = null;
        }
        setWaferDetail({
          wafer_id: uploadedWaferId,
          lot_id: "CUSTOM_UPLOAD",
          product_code: "CSV 上传",
          yield_pct: parsed.yieldPct,
          wafer_map: parsed.waferMap,
        });
      }
      runStreamAnalysis(
        {
          csv_text: csvText,
          wafer_id: uploadedWaferId,
          lot_id: "CUSTOM_UPLOAD",
          force_deep: forceDeep,
        },
        parsed ? { onRejected } : {}
      );
    };
    reader.readAsText(file);
    e.target.value = "";
  };

  const handleYmsFollowup = async () => {
    const q = ymsFollowupInput.trim();
    const aid = doneData?.analysis_id;
    if (ymsFollowupBusy || !aid || !q) return;
    if (ymsFollowupBusyRef.current) return;
    ymsFollowupBusyRef.current = true;
    if (followupAbortRef.current) {
      followupAbortRef.current.abort();
    }
    const controller = new AbortController();
    followupAbortRef.current = controller;
    setYmsFollowupBusy(true);
    setErrorMsg("");
    try {
      const history = ymsFollowups.slice(-5).flatMap((turn) => [
        { role: "user", content: turn.q },
        { role: "assistant", content: turn.a },
      ]);
      const r = await fetch(`/api/yms/analyses/${encodeURIComponent(aid)}/followup`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, history }),
        signal: controller.signal,
      });
      if (!r.ok) {
        throw new Error(await readHttpError(r));
      }
      const d = await r.json().catch(() => ({}));
      if (followupAbortRef.current !== controller) return;
      setYmsFollowups((prev) => [...prev, { q, a: d.answer || "暂无回复内容。" }]);
      setYmsFollowupInput("");
    } catch (e) {
      if (e.name === "AbortError" || followupAbortRef.current !== controller) return;
      setErrorMsg(`追问失败: ${e.message}`);
    } finally {
      if (followupAbortRef.current === controller) {
        followupAbortRef.current = null;
        ymsFollowupBusyRef.current = false;
        setYmsFollowupBusy(false);
      }
    }
  };

  const handleOpenAnalysisInWorkbench = async (analysisId) => {
    if (!analysisId) return;
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
      pendingCsvRollbackRef.current = null;
      setRunning(false);
    }
    if (replayAbortRef.current) {
      replayAbortRef.current.abort();
    }
    const controller = new AbortController();
    replayAbortRef.current = controller;
    try {
      const resp = await fetch(`/api/yms/analyses/${encodeURIComponent(analysisId)}`, {
        signal: controller.signal,
      });
      if (!resp.ok) {
        throw new Error(await readHttpError(resp));
      }
      const rec = await resp.json();
      if (replayAbortRef.current !== controller) return;
      resetAnalysis();
      const curLots = lotsRef.current;
      const isDuckDbLot = Boolean(rec.lot_id && curLots.some((l) => l.lot_id === rec.lot_id));
      if (isDuckDbLot) {
        pendingWaferRef.current = selectedLot !== rec.lot_id ? rec.wafer_id : null;
        if (
          shouldHoldPendingWafer({
            targetLotId: rec.lot_id,
            targetWaferId: rec.wafer_id,
            currentLotId: selectedLotRef.current,
            currentWafers: wafersRef.current,
          })
        ) {
          pendingWaferRef.current = rec.wafer_id;
        }
        setSelectedLot(rec.lot_id);
        if (rec.wafer_id) setSelectedWaferId(rec.wafer_id);
        const curWaferId = selectedWaferIdRef.current;
        const curDetail = waferDetailRef.current;
        if (
          rec.wafer_id &&
          curWaferId === rec.wafer_id &&
          (curDetail?.lot_id === "CUSTOM_UPLOAD" ||
            curDetail?.wafer_id !== rec.wafer_id ||
            !curDetail?.wafer_map)
        ) {
          setWaferReloadTick((t) => t + 1);
        }
      } else {
        if (waferDetailAbortRef.current) {
          waferDetailAbortRef.current.abort();
          waferDetailAbortRef.current = null;
        }
        const replayedWaferMap = extractWaferMapFromTrace(rec.trace, rec.report);
        const baseDetail = {
          wafer_id: rec.wafer_id || "CUSTOM-WAFER",
          lot_id: rec.lot_id || "CUSTOM_UPLOAD",
          product_code: "CSV 上传（历史回看）",
          yield_pct: rec.yield_pct,
          wafer_map: null,
        };
        setWaferDetail(replayedWaferMap ? { ...baseDetail, wafer_map: replayedWaferMap } : baseDetail);
      }
      const replayed = extractReplayFromTrace(rec.trace);
      const replayedSteps = extractWaferRoutingFromTrace(rec.trace);
      if (replayed.classifyData) setClassifyData(replayed.classifyData);
      if (replayed.vlmData) setVlmData(replayed.vlmData);
      if (replayed.commonalityData) setCommonalityData(replayed.commonalityData);
      if (replayedSteps.length > 0) {
        setReplayedRouting(replayedSteps);
      }
      if (replayed.toolCalls.length > 0) setToolCalls(replayed.toolCalls);
      if (replayed.verifyEvents.length > 0) setVerifyEvents(replayed.verifyEvents);
      setDoneData({
        analysis_id: rec.analysis_id,
        wafer_id: rec.wafer_id,
        lot_id: rec.lot_id,
        vision_route: rec.vision_route,
        status: rec.status,
        linked_case_id: rec.linked_case_id || null,
        rejection_reason: rec.rejection_reason || null,
        report: rec.report,
        usage: rec.usage,
      });
      setReviewStatus(rec.status || "pending_review");
      const replayFb = buildReplayReviewFeedback(rec, casesDataRef.current?.cases);
      if (replayFb) {
        setReviewFeedback(replayFb);
      }
      setYmsSubTab("diagnose");
      return { ok: true };
    } catch (e) {
      if (e.name === "AbortError" || replayAbortRef.current !== controller) {
        return { ok: false, aborted: true };
      }
      setErrorMsg(`工作台回看加载失败: ${e.message}`);
      return { ok: false, error: e.message };
    } finally {
      if (replayAbortRef.current === controller) {
        replayAbortRef.current = null;
      }
    }
  };

  const handleReview = async (decision) => {
    const aid = doneData?.analysis_id;
    if (reviewBusy || !aid) return;
    if (reviewBusyRef.current) return;
    reviewBusyRef.current = true;
    if (reviewAbortRef.current) {
      reviewAbortRef.current.abort();
    }
    const controller = new AbortController();
    reviewAbortRef.current = controller;
    setReviewBusy(true);
    setErrorMsg("");
    setReviewFeedback({ text: "", caseId: null, isRejected: false });
    try {
      const resp = await fetch(`/api/yms/analyses/${encodeURIComponent(aid)}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decision,
          rejection_reason: decision === "rejected" ? rejectReason : null,
        }),
        signal: controller.signal,
      });
      if (!resp.ok) {
        const msg = await readHttpError(resp);
        if (reviewAbortRef.current === controller) {
          setErrorMsg(`人工复核提交失败: ${msg}`);
        }
        return;
      }
      const d = await resp.json().catch(() => ({}));
      if (reviewAbortRef.current !== controller) return;
      const previousStatus = reviewStatus || doneDataRef.current?.status || "pending_review";
      setReviewStatus(decision);
      setDoneData((prev) =>
        prev && prev.analysis_id === aid
          ? {
              ...prev,
              status: decision,
              linked_case_id: decision === "confirmed" ? d.case_id || prev.linked_case_id || null : null,
              rejection_reason: decision === "rejected" ? rejectReason : null,
            }
          : prev
      );
      if (decision === "confirmed") {
        setReviewFeedback({
          text: d.case_id
            ? d.merged
              ? `已确认并去重合并至生效案例 ${d.case_id}（命中次数 +1）。`
              : `已确认并沉淀为新案例 ${d.case_id}，已即时进入 Case Memory 召回库。`
            : "已确认归因结论。",
          caseId: d.case_id || null,
          isRejected: false,
        });
      } else {
        const revokedHint =
          Array.isArray(d.revoked_case_ids) && d.revoked_case_ids.length > 0
            ? `，并同步作废关联生效案例 ${d.revoked_case_ids.join(" / ")} 防记忆污染`
            : "";
        setReviewFeedback({
          text: `已提交驳回标注（${rejectReason}）${revokedHint}。`,
          caseId: null,
          isRejected: true,
        });
      }
      setWorkbenchReviewSync({
        analysisId: aid,
        decision,
        previousStatus,
        caseId: d.case_id || null,
        rejectionReason: decision === "rejected" ? rejectReason : null,
        seq: Date.now(),
      });
      setShowRejectBox(false);
      refreshCases();
    } catch (e) {
      if (e.name === "AbortError" || reviewAbortRef.current !== controller) return;
      setErrorMsg(`人工复核提交失败: ${e.message}`);
    } finally {
      if (reviewAbortRef.current === controller) {
        reviewAbortRef.current = null;
        reviewBusyRef.current = false;
        setReviewBusy(false);
      }
    }
  };

  const buildExternalReviewFeedback = (decision, meta = {}) => {
    if (decision === "confirmed" && meta.caseId) {
      return {
        text: `已在审计队列确认复核并关联生效案例 ${meta.caseId}。`,
        caseId: meta.caseId,
        isRejected: false,
      };
    }
    if (decision === "rejected") {
      return {
        text: `已在审计队列驳回标注（原因：${meta.rejectionReason || "未填写原因"}）。`,
        caseId: null,
        isRejected: true,
      };
    }
    return null;
  };

  const handleExternalAnalysisReviewed = (analysisId, decision, meta = {}) => {
    if (!analysisId || !decision) return;
    if (doneDataRef.current?.analysis_id === analysisId) {
      setReviewStatus(decision);
      setShowRejectBox(false);
      const nextFb = buildExternalReviewFeedback(decision, meta);
      if (nextFb) setReviewFeedback(nextFb);
      else setReviewFeedback({ text: "", caseId: null });
    }
    setDoneData((prev) =>
      prev && prev.analysis_id === analysisId
        ? {
            ...prev,
            status: decision,
            linked_case_id: decision === "confirmed" ? meta.caseId || null : null,
            rejection_reason: decision === "rejected" ? meta.rejectionReason || null : null,
          }
        : prev
    );
  };

  const handleCaseStatusChanged = (caseId, nextStatus) => {
    if (!caseId || (nextStatus !== "revoked" && nextStatus !== "active")) return;
    if (doneDataRef.current?.linked_case_id === caseId) {
      const nextFb = buildCaseGovernanceSyncFeedback(caseId, nextStatus);
      if (nextFb) {
        setReviewFeedback(nextFb);
      }
    }
  };

  const report = doneData?.report;
  const routeInfo = doneData ? ROUTE_BADGE[doneData.vision_route] || ROUTE_BADGE.onnx_only : null;
  const fdcOnline = hubSummary?.agents?.some((a) => a.id === "fdc-agent" && a.live_status === "online");
  const mappedFdcTools = new Set(
    (Array.isArray(hubSummary?.fdc_bridge_tools) && hubSummary.fdc_bridge_tools.length > 0
      ? hubSummary.fdc_bridge_tools
      : DEFAULT_MAPPED_FDC_TOOLS
    ).map((t) => String(t).trim().toUpperCase())
  );
  const onnxEntries = Object.entries(classifyData?.probabilities || {});
  const activeRoutingSteps =
    Array.isArray(waferDetail?.routing) && waferDetail.routing.length > 0
      ? waferDetail.routing
      : replayedRouting;
  const visitedChamberKeys = new Set(
    activeRoutingSteps
      .map((r) =>
        `${String(r?.step_id || "").trim()}|${String(r?.tool_id || "").trim()}|${String(r?.chamber_id || "").trim()}`
      )
      .filter((k) => k !== "||")
  );

  const navItems = [
    { id: "yms", label: "YMS 良率归因", icon: Cpu, badge: "在线" },
    { id: "fdc", label: "FDC 设备波形", icon: Waves, badge: fdcOnline ? "在线" : "独立" },
    { id: "registry", label: "Agent 注册中心", icon: Blocks, badge: hubSummary ? `${hubSummary.online_count}/${hubSummary.total_registered}` : "" },
  ];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100 flex transition-colors">
      {mobileDrawerOpen && (
        <div
          aria-hidden="true"
          onClick={() => closeMobileDrawer(true)}
          className="fixed inset-0 z-20 bg-slate-950/40 backdrop-blur-[1px] md:hidden"
        />
      )}
      <aside
        ref={asideDrawerRef}
        tabIndex={mobileDrawerOpen ? -1 : undefined}
        role={mobileDrawerOpen ? "dialog" : undefined}
        aria-modal={mobileDrawerOpen ? "true" : undefined}
        aria-label={mobileDrawerOpen ? "主导航抽屉" : undefined}
        aria-hidden={isMobileViewport && !sidebarOpen ? "true" : undefined}
        className={`fixed inset-y-0 left-0 z-30 w-56 shadow-2xl md:sticky md:inset-auto md:top-0 md:h-screen md:self-start md:z-auto md:shadow-none ${
          sidebarOpen
            ? "translate-x-0 visible pointer-events-auto md:w-52"
            : "-translate-x-full invisible pointer-events-none md:translate-x-0 md:visible md:pointer-events-auto md:w-16"
        } shrink-0 border-r border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 flex flex-col transition-all duration-200`}
      >
        <div className="h-14 shrink-0 px-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          {sidebarOpen && (
            <div className="flex items-center gap-2 overflow-hidden">
              <div className="w-7 h-7 rounded-lg bg-indigo-600 text-white flex items-center justify-center font-bold text-xs shrink-0">
                Fab
              </div>
              <span className="text-xs font-bold tracking-tight truncate">Fab AI 协同平台</span>
            </div>
          )}
          <button
            ref={asideToggleBtnRef}
            type="button"
            onClick={() => (mobileDrawerOpen ? closeMobileDrawer(true) : setSidebarOpen((o) => !o))}
            className="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300 mx-auto focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            title={sidebarOpen ? "收起侧栏" : "展开侧栏"}
            aria-label={sidebarOpen ? "收起侧栏" : "展开侧栏"}
            aria-expanded={sidebarOpen}
            aria-controls="fab-primary-nav"
          >
            {sidebarOpen ? <PanelLeftClose className="w-4 h-4" /> : <PanelLeftOpen className="w-4 h-4" />}
          </button>
        </div>

        <nav id="fab-primary-nav" aria-label="主导航" className="flex-1 min-h-0 overflow-y-auto p-2 space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeView === item.id;
            const collapsedAriaLabel = getNavItemAccessibleLabel(item, sidebarOpen);
            return (
              <button
                type="button"
                key={item.id}
                onClick={() => {
                  setActiveView(item.id);
                  if (isMobileViewport || (typeof window !== "undefined" && window.innerWidth < 768)) {
                    closeMobileDrawer(resolveMobileDrawerCloseFocusTarget("navigate"));
                  }
                }}
                title={item.badge ? `${item.label}（${item.badge}）` : item.label}
                aria-label={collapsedAriaLabel}
                aria-current={active ? "page" : undefined}
                className={`w-full flex items-center ${sidebarOpen ? "" : "md:justify-center"} gap-2.5 px-2.5 py-2 rounded-lg text-xs font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                  active
                    ? "bg-indigo-50 text-indigo-700 dark:bg-indigo-500/20 dark:text-indigo-200"
                    : "text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
                }`}
              >
                <Icon aria-hidden="true" className="w-4 h-4 shrink-0" />
                {sidebarOpen && (
                  <>
                    <span className="flex-1 text-left truncate">{item.label}</span>
                    {item.badge && (
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                        {item.badge}
                      </span>
                    )}
                  </>
                )}
              </button>
            );
          })}
        </nav>

        <div className="shrink-0 p-2 border-t border-slate-200 dark:border-slate-800 space-y-1">
          <button
            type="button"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            className={`w-full flex items-center ${sidebarOpen ? "" : "md:justify-center"} gap-2.5 px-2.5 py-2 rounded-lg text-xs font-medium text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500`}
            title="切换亮色/暗色主题"
            aria-label={isDark ? "切换亮色主题" : "切换暗色主题"}
            aria-pressed={isDark}
          >
            {isDark ? <Sun aria-hidden="true" className="w-4 h-4 text-amber-400 shrink-0" /> : <Moon aria-hidden="true" className="w-4 h-4 text-indigo-600 shrink-0" />}
            {sidebarOpen && <span>{isDark ? "切换亮色" : "切换暗色"}</span>}
          </button>
        </div>
      </aside>

      <div className="flex-1 min-w-0 flex flex-col">
        <header className="min-h-[3.5rem] py-2 border-b border-slate-200 dark:border-slate-800 bg-white/90 dark:bg-slate-900/80 backdrop-blur px-4 sm:px-5 flex flex-wrap items-center justify-between gap-2 sticky top-0 z-10">
          <div className="flex items-center gap-2 min-w-0">
            <button
              ref={mobileMenuBtnRef}
              type="button"
              onClick={() => setSidebarOpen((o) => !o)}
              aria-label={sidebarOpen ? "收起导航抽屉" : "打开导航抽屉"}
              aria-expanded={sidebarOpen}
              aria-controls="fab-primary-nav"
              className="md:hidden p-1.5 rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300 shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            >
              <PanelLeftOpen className="w-4 h-4" />
            </button>
            <h1
              ref={viewHeadingRef}
              tabIndex={-1}
              className="text-sm font-bold tracking-tight text-slate-900 dark:text-slate-100 truncate focus:outline-none"
            >
              {activeView === "yms"
                ? "晶圆良率归因 Agent 工作台 (YMS)"
                : activeView === "fdc"
                ? "刻蚀设备 FDC 排障工作台 (LAM 9600)"
                : "Fab AI 可插拔 Agent 注册中心"}
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            {health && activeView === "yms" && (
              <>
                <span className={`px-2 py-0.5 rounded border font-medium ${health.onnx_ready ? "bg-emerald-50 border-emerald-300 text-emerald-700 dark:bg-emerald-500/15 dark:border-emerald-500/30 dark:text-emerald-300" : "bg-red-50 border-red-300 text-red-700 dark:bg-red-500/15 dark:border-red-500/30 dark:text-red-300"}`}>
                  ONNX: {health.onnx_ready ? "Ready" : "Offline"}
                </span>
                <span className={`px-2 py-0.5 rounded border font-medium ${health.vlm_configured ? "bg-purple-50 border-purple-300 text-purple-700 dark:bg-purple-500/15 dark:border-purple-500/30 dark:text-purple-300" : "bg-slate-100 border-slate-300 text-slate-600 dark:bg-slate-800 dark:border-slate-700 dark:text-slate-300"}`}>
                  VLM: {health.vlm_configured ? health.vlm_model : "Fallback"}
                </span>
                <span className={`px-2 py-0.5 rounded border font-medium ${fdcOnline ? "bg-sky-50 border-sky-300 text-sky-700 dark:bg-sky-500/15 dark:border-sky-500/30 dark:text-sky-300" : "bg-slate-100 border-slate-300 text-slate-600 dark:bg-slate-800 dark:border-slate-700 dark:text-slate-300"}`}>
                  FDC联动: {fdcOnline ? "已在线 (:8001)" : "离线降级"}
                </span>
              </>
            )}
            {activeView === "fdc" && (
              <a
                href={fdcUrl}
                target="_blank"
                rel="noreferrer"
                className="px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 text-xs font-medium flex items-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              >
                <ExternalLink className="w-3 h-3" />
                原版 FDC (:8001)
              </a>
            )}
          </div>
        </header>

        <main id="fab-main-content" className="flex-1 flex flex-col min-w-0">
        <div hidden={activeView !== "registry"} className={activeView === "registry" ? "flex-1" : "hidden"}>
          <AgentRegistryView
            hub={hubSummary}
            loading={hubLoading}
            error={hubError}
            onRefresh={refreshHub}
            onSelectAgent={(v) => setActiveView(v)}
            active={activeView === "registry"}
          />
        </div>

        <div hidden={activeView !== "fdc"} className={activeView === "fdc" ? "flex-1 flex flex-col" : "hidden"}>
          <FdcWorkbenchView
            isDark={isDark}
            active={activeView === "fdc"}
            modalBlocked={modalOverlayOpen}
            targetWaferId={fdcTargetWaferId}
            targetJumpSeq={fdcJumpSeq}
          />
        </div>

        <div hidden={activeView !== "yms"} className={activeView === "yms" ? "flex-1 flex flex-col" : "hidden"}>
          <div className="border-b border-slate-200 dark:border-slate-800/80 bg-white dark:bg-slate-900/60 px-3 sm:px-5 py-2 flex flex-wrap items-center justify-between gap-2">
            <div role="tablist" aria-label="YMS 功能视图切换" className="flex flex-wrap items-center gap-1.5">
              <button
                ref={(el) => {
                  ymsTabRefs.current[0] = el;
                }}
                id="yms-tab-diagnose"
                type="button"
                role="tab"
                aria-selected={ymsSubTab === "diagnose"}
                aria-controls="yms-panel-diagnose"
                tabIndex={ymsSubTab === "diagnose" ? 0 : -1}
                onClick={() => setYmsSubTab("diagnose")}
                onKeyDown={(e) => {
                  const nextIdx = resolveNextTabIndex(e.key, 0, 2);
                  if (nextIdx === null) return;
                  e.preventDefault();
                  const nextTab = nextIdx === 0 ? "diagnose" : "kb_cases";
                  setYmsSubTab(nextTab);
                  if (nextTab === "kb_cases") refreshCases();
                  ymsTabRefs.current[nextIdx]?.focus();
                }}
                className={`px-3 py-1 rounded-lg text-xs font-semibold transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:ring-offset-white dark:focus-visible:ring-offset-slate-900 ${
                  ymsSubTab === "diagnose"
                    ? "bg-indigo-600 text-white"
                    : "text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
                }`}
              >
                🔍 良率归因工作台
              </button>
              <button
                ref={(el) => {
                  ymsTabRefs.current[1] = el;
                }}
                id="yms-tab-kb-cases"
                type="button"
                role="tab"
                aria-selected={ymsSubTab === "kb_cases"}
                aria-controls="yms-panel-kb-cases"
                tabIndex={ymsSubTab === "kb_cases" ? 0 : -1}
                onClick={() => {
                  setYmsSubTab("kb_cases");
                  refreshCases();
                }}
                onKeyDown={(e) => {
                  const nextIdx = resolveNextTabIndex(e.key, 1, 2);
                  if (nextIdx === null) return;
                  e.preventDefault();
                  const nextTab = nextIdx === 0 ? "diagnose" : "kb_cases";
                  setYmsSubTab(nextTab);
                  if (nextTab === "kb_cases") refreshCases();
                  ymsTabRefs.current[nextIdx]?.focus();
                }}
                className={`px-3 py-1 rounded-lg text-xs font-semibold transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:ring-offset-white dark:focus-visible:ring-offset-slate-900 ${
                  ymsSubTab === "kb_cases"
                    ? "bg-indigo-600 text-white"
                    : "text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
                }`}
              >
                📚 工艺知识库 · 案例治理 ({casesData.active_count})
              </button>
            </div>

            {ymsSubTab === "diagnose" && (
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-slate-600 dark:text-slate-300 flex items-center gap-1">
                  <Zap className="w-3.5 h-3.5 text-amber-500" />
                  一键体验：
                </span>
                {QUICK_DEMOS.map((demo) => (
                  <button
                    type="button"
                    key={demo.waferId}
                    onClick={() => handleQuickDemo(demo)}
                    disabled={running}
                    title={demo.desc}
                    className={`px-3 py-1 rounded-full border text-xs font-medium transition disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${demo.accent}`}
                  >
                    {demo.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          <div
            id="yms-panel-kb-cases"
            role="tabpanel"
            aria-labelledby="yms-tab-kb-cases"
            hidden={ymsSubTab !== "kb_cases"}
            className={ymsSubTab === "kb_cases" ? "flex-1" : "hidden"}
          >
            <YmsCaseKnowledgeView
              casesData={casesData}
              casesError={casesError}
              onRefreshCases={refreshCases}
              active={activeView === "yms" && ymsSubTab === "kb_cases"}
              modalBlocked={modalOverlayOpen}
              onOpenAnalysisInWorkbench={handleOpenAnalysisInWorkbench}
              onAnalysisReviewed={handleExternalAnalysisReviewed}
              onCaseStatusChanged={handleCaseStatusChanged}
              externalReviewSync={workbenchReviewSync}
              focusCaseTarget={focusCaseTarget}
              onFocusCaseConsumed={(consumed) =>
                setFocusCaseTarget((prev) =>
                  prev && consumed && prev.caseId === consumed.caseId && prev.seq === consumed.seq
                    ? null
                    : prev
                )
              }
            />
          </div>

          <div
            id="yms-panel-diagnose"
            role="tabpanel"
            aria-labelledby="yms-tab-diagnose"
            hidden={ymsSubTab !== "diagnose"}
            className={ymsSubTab === "diagnose" ? "flex-1 flex flex-col" : "hidden"}
          >
          <div className="border-b border-slate-200 dark:border-slate-800/80 bg-slate-100/70 dark:bg-slate-900/40 px-3 sm:px-5 py-2 flex flex-wrap items-center gap-2.5 sm:gap-3">
            <div className="flex items-center gap-2 min-w-0 max-w-full">
              <label htmlFor="yms-lot-select" className="text-xs font-medium text-slate-600 dark:text-slate-400 shrink-0">
                批次
              </label>
              <select
                id="yms-lot-select"
                name="yms-lot-select"
                value={selectedLot}
                onChange={(e) => handleLotChange(e.target.value)}
                className="min-w-0 max-w-full bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-lg px-2.5 py-1 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus-visible:ring-indigo-500"
              >
                {lots.map((l) => (
                  <option key={l.lot_id} value={l.lot_id}>
                    {l.lot_id} · 均良率 {l.avg_yield_pct}% ({l.abnormal_wafers}/{l.wafer_count} 异常)
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-2 min-w-0 max-w-full">
              <label htmlFor="yms-wafer-select" className="text-xs font-medium text-slate-600 dark:text-slate-400 shrink-0">
                晶圆
              </label>
              <select
                id="yms-wafer-select"
                name="yms-wafer-select"
                value={selectedWaferId}
                onChange={(e) => handleWaferChange(e.target.value)}
                className="min-w-0 max-w-full bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-lg px-2.5 py-1 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus-visible:ring-indigo-500"
              >
                {wafers.map((w) => (
                  <option key={w.wafer_id} value={w.wafer_id}>
                    {w.wafer_id} · {w.yield_pct}% · {w.true_pattern}
                    {w.is_composite ? " [复合]" : ""}
                  </option>
                ))}
              </select>
            </div>

            <label htmlFor="yms-force-deep" className="flex items-center gap-1.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
              <input
                id="yms-force-deep"
                name="yms-force-deep"
                type="checkbox"
                checked={forceDeep}
                onChange={(e) => setForceDeep(e.target.checked)}
                className="rounded accent-indigo-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              />
              强制深度
            </label>

            {running ? (
              <button
                type="button"
                onClick={cancelYmsStream}
                className="px-3.5 py-1 rounded-lg bg-red-600 hover:bg-red-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:ring-offset-white dark:focus-visible:ring-offset-slate-900"
              >
                <Square className="w-3 h-3" />
                中止分析
              </button>
            ) : (
              <button
                type="button"
                onClick={handleAnalyzeSelected}
                disabled={!selectedWaferId}
                className="px-3.5 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:ring-offset-white dark:focus-visible:ring-offset-slate-900"
              >
                <Play className="w-3.5 h-3.5" />
                开始归因
              </button>
            )}

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={running}
              className="px-3 py-1 rounded-lg bg-white dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 disabled:opacity-50 disabled:cursor-not-allowed border border-slate-300 dark:border-slate-700 text-xs text-slate-700 dark:text-slate-200 flex items-center gap-1.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            >
              <Upload className="w-3.5 h-3.5" />
              上传晶圆图 CSV
            </button>
            <button
              type="button"
              onClick={() => {
                if (!waferDetail?.wafer_map) return;
                const csv = waferDetail.wafer_map.map((row) => row.join(",")).join("\n");
                const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
                const url = URL.createObjectURL(blob);
                const a = document.createElement("a");
                a.href = url;
                a.download = `${waferDetail.wafer_id || "sample_wafer"}_map.csv`;
                a.style.display = "none";
                document.body.appendChild(a);
                try {
                  a.click();
                } finally {
                  a.remove();
                  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
                }
              }}
              disabled={!waferDetail?.wafer_map}
              className="px-2.5 py-1 rounded-lg bg-white dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 disabled:opacity-50 disabled:cursor-not-allowed border border-slate-300 dark:border-slate-700 text-xs text-slate-600 dark:text-slate-300 flex items-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              title="导出当前晶圆图为标准 CSV 样例"
            >
              <Download className="w-3.5 h-3.5" />
              导出晶圆样例
            </button>
            <input ref={fileInputRef} type="file" accept=".csv" onChange={handleCsvUpload} className="hidden" />
          </div>

          <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-4 sm:gap-5 p-3 sm:p-5 max-w-[1600px] w-full mx-auto">
            {catalogError && (
              <div
                role="alert"
                aria-live="assertive"
                className="lg:col-span-12 bg-amber-50 dark:bg-amber-950/40 border border-amber-300 dark:border-amber-500/40 rounded-xl p-3 text-xs text-amber-800 dark:text-amber-200 flex flex-wrap items-center justify-between gap-2"
              >
                <span>{catalogError}</span>
                <button
                  type="button"
                  onClick={() => setCatalogReloadTick((t) => t + 1)}
                  className="px-2.5 py-1 rounded-lg bg-white dark:bg-slate-900 border border-amber-300 dark:border-amber-700 text-[11px] font-medium hover:bg-amber-100 dark:hover:bg-amber-900/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                >
                  重新加载
                </button>
              </div>
            )}
            <section className="lg:col-span-5 flex flex-col gap-4">
              <WaferMapCanvas
                waferMap={waferDetail?.wafer_map}
                title={waferDetail ? `${waferDetail.wafer_id} (${waferDetail.product_code})` : "晶圆热力图"}
                isDark={isDark}
              />

              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 sm:gap-3">
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-3 shadow-sm">
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">实测良率</div>
                  <div className="text-xl font-bold text-emerald-600 dark:text-emerald-400 mt-0.5">
                    {classifyData?.feature_summary?.yield_pct ?? waferDetail?.yield_pct ?? "--"}%
                  </div>
                </div>
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-3 shadow-sm">
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">ONNX 耗时</div>
                  <div className="text-xl font-bold text-sky-600 dark:text-sky-400 mt-0.5">
                    {classifyData ? `${classifyData.inference_ms} ms` : "--"}
                  </div>
                </div>
                <div className="col-span-2 sm:col-span-1 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-3 shadow-sm">
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">ONNX Top-1</div>
                  <div
                    title={classifyData ? `${classifyData.top1_label} (${(classifyData.top1_prob * 100).toFixed(1)}%)` : undefined}
                    className="text-sm font-bold text-slate-900 dark:text-slate-100 mt-1 truncate"
                  >
                    {classifyData ? `${classifyData.top1_label} (${(classifyData.top1_prob * 100).toFixed(1)}%)` : "--"}
                  </div>
                </div>
              </div>

              {classifyData && (
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm">
                  <div className="flex items-center justify-between mb-2">
                    <h3 className="text-xs font-semibold text-slate-800 dark:text-slate-200 flex items-center gap-1.5">
                      <Activity className="w-3.5 h-3.5 text-sky-500" />
                      ONNX 轻量小模型 {showAllOnnx ? "全 9 类" : "Top-5"} 概率分布 (ONNX-01)
                    </h3>
                    <div className="flex items-center gap-1.5">
                      {classifyData.needs_vlm_review && (
                        <span className="text-[10px] px-2 py-0.5 rounded bg-purple-100 text-purple-800 border border-purple-300 dark:bg-purple-500/20 dark:text-purple-300 font-medium">
                          触发 VLM
                        </span>
                      )}
                      <button
                        type="button"
                        aria-expanded={showAllOnnx}
                        onClick={() => setShowAllOnnx((v) => !v)}
                        className="text-[11px] text-indigo-600 dark:text-indigo-400 hover:underline rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                      >
                        {showAllOnnx ? "收起" : "全部9类"}
                      </button>
                    </div>
                  </div>
                  <div className="space-y-1.5">
                    {(showAllOnnx ? onnxEntries : onnxEntries.slice(0, 5)).map(([cls, prob]) => (
                      <div key={cls} className="flex items-center gap-2 text-xs">
                        <span className="w-20 text-slate-700 dark:text-slate-300 truncate font-medium">{cls}</span>
                        <div className="flex-1 bg-slate-200 dark:bg-slate-800 rounded-full h-2 overflow-hidden">
                          <div className="bg-indigo-500 h-2 rounded-full" style={{ width: `${Math.max(2, prob * 100)}%` }} />
                        </div>
                        <span className="w-12 text-right text-slate-600 dark:text-slate-400">{(prob * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {vlmData && (
                <div className="bg-purple-50 dark:bg-purple-950/30 border border-purple-300 dark:border-purple-500/40 rounded-xl p-4 shadow-sm">
                  <div className="flex items-center justify-between mb-1.5">
                    <span className="text-xs font-semibold text-purple-800 dark:text-purple-200 flex items-center gap-1.5">
                      <Eye className="w-3.5 h-3.5" />
                      VLM 视觉复核 ({vlmData.model}) · {vlmData.evidence_id}
                    </span>
                    <span className="text-[11px] text-purple-700 dark:text-purple-300">{vlmData.latency_ms} ms</span>
                  </div>
                  <p className="text-xs text-slate-800 dark:text-slate-200 leading-relaxed">{vlmData.visual_observation}</p>
                  <div className="mt-2 flex flex-wrap gap-2 text-[11px]">
                    <span className="px-2 py-0.5 rounded bg-purple-200/80 text-purple-900 dark:bg-purple-500/20 dark:text-purple-200 font-medium">
                      复核主类: {vlmData.final_label}
                    </span>
                    {vlmData.is_composite && (
                      <span className="px-2 py-0.5 rounded bg-red-100 text-red-800 dark:bg-red-500/20 dark:text-red-200 font-medium">
                        复合缺陷{vlmData.secondary_label ? `: +${vlmData.secondary_label}` : ""}
                      </span>
                    )}
                  </div>
                </div>
              )}

              {commonalityData && (commonalityData.suspects || []).length > 0 && (
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm">
                  <h3 className="text-xs font-semibold text-slate-800 dark:text-slate-200 mb-2 flex items-center gap-1.5">
                    <Database className="w-3.5 h-3.5 text-amber-500" />
                    MES 共性归因矩阵（Fisher 检验 · {commonalityData.abnormal_wafers}/{commonalityData.total_wafers} 异常片）
                  </h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left">
                      <thead className="text-slate-600 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800">
                        <tr>
                          <th className="py-1.5">ID</th>
                          <th>机台 / 腔室</th>
                          <th className="text-right">良率Δ</th>
                          <th className="text-right">p值</th>
                          <th className="text-right">FDC</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200 dark:divide-slate-800/70">
                        {commonalityData.suspects.map((s) => {
                          const hasFdc = mappedFdcTools.has(String(s.tool_id || "").trim().toUpperCase());
                          const chamberKey = `${String(s.step_id || "").trim()}|${String(s.tool_id || "").trim()}|${String(s.chamber_id || "").trim()}`;
                          const waferVisited = visitedChamberKeys.size > 0 && visitedChamberKeys.has(chamberKey);
                          return (
                            <tr
                              key={s.evidence_id}
                              className={
                                s.is_significant
                                  ? "bg-red-50 text-red-800 dark:bg-red-500/10 dark:text-red-200"
                                  : "text-slate-700 dark:text-slate-300"
                              }
                            >
                              <td className="py-1.5 font-mono text-[11px]">{s.evidence_id}</td>
                              <td className="font-medium">
                                {s.tool_id} / <span className="font-bold">{s.chamber_id}</span>
                                {waferVisited && (
                                  <span
                                    title="当前分析晶圆实际经过该嫌疑腔室"
                                    className="ml-1 inline-block px-1 py-0.2 rounded bg-sky-100 text-sky-800 dark:bg-sky-500/20 dark:text-sky-200 text-[9px] font-normal"
                                  >
                                    本片实访
                                  </span>
                                )}
                                {s.composite_adjusted && (
                                  <span
                                    title="复合双腔室去稀释校正"
                                    className="ml-1 inline-block px-1 py-0.2 rounded bg-amber-100 text-amber-800 dark:bg-amber-500/20 dark:text-amber-200 text-[9px] font-normal"
                                  >
                                    复合校正
                                  </span>
                                )}
                              </td>
                              <td
                                className="text-right"
                                title={
                                  s.yield_delta_raw_pct != null && s.yield_delta_raw_pct !== s.yield_delta_pct
                                    ? `去稀释良率Δ ${s.yield_delta_pct}%（未校正原始Δ ${s.yield_delta_raw_pct}%）`
                                    : undefined
                                }
                              >
                                {s.yield_delta_pct}%
                              </td>
                              <td
                                className="text-right font-mono"
                                title={
                                  s.p_value_fdr != null
                                    ? `Fisher p=${s.p_value} · BH-FDR q=${s.p_value_fdr}${s.residual_p_value_fdr != null ? ` · 残差 q=${s.residual_p_value_fdr}` : ""}`
                                    : undefined
                                }
                              >
                                {s.p_value}
                              </td>
                              <td className="text-right">
                                {hasFdc ? (
                                  <button
                                    type="button"
                                    onClick={() => setFdcDrawerTarget(s)}
                                    className="px-1.5 py-0.5 rounded bg-indigo-100 hover:bg-indigo-200 text-indigo-800 dark:bg-indigo-500/20 dark:hover:bg-indigo-500/35 dark:text-indigo-200 text-[10px] font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                                  >
                                    波形
                                  </button>
                                ) : (
                                  <span className="text-[10px] text-slate-600 dark:text-slate-400">未接入</span>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>

            <section className="lg:col-span-7 flex flex-col gap-4">
              {errorMsg && (
                <div
                  role="alert"
                  aria-live="assertive"
                  className="bg-red-50 dark:bg-red-950/60 border border-red-300 dark:border-red-500/50 rounded-xl p-3 text-xs text-red-700 dark:text-red-200"
                >
                  错误：{errorMsg}
                </div>
              )}

              {stageMsg && (
                <div
                  role="status"
                  aria-live="polite"
                  className="bg-indigo-50 dark:bg-indigo-950/50 border border-indigo-300 dark:border-indigo-500/40 rounded-xl p-3 text-xs text-indigo-800 dark:text-indigo-200 flex items-center gap-2 animate-pulse font-medium"
                >
                  <Sparkles className="w-4 h-4 shrink-0" />
                  {stageMsg}
                </div>
              )}

              {report ? (
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col gap-4 shadow-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2 min-w-0">
                      <span className={`text-xs px-2.5 py-0.5 rounded-full border font-semibold ${SEVERITY_BADGE[report.severity] || SEVERITY_BADGE.medium}`}>
                        {SEVERITY_ZH[report.severity] || report.severity?.toUpperCase()}
                      </span>
                      <span className="text-sm font-bold text-slate-900 dark:text-slate-100 break-words">
                        {report.defect_pattern}
                        {report.is_composite ? "（复合缺陷）" : ""}
                      </span>
                      {routeInfo && (
                        <span className={`text-[11px] px-2 py-0.5 rounded border font-medium ${routeInfo.cls}`}>
                          {routeInfo.text}
                        </span>
                      )}
                    </div>
                    <a
                      href={`/api/yms/analyses/${encodeURIComponent(doneData.analysis_id)}/report.md`}
                      target="_blank"
                      rel="noreferrer"
                      className="px-3 py-1 rounded-lg bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 border border-slate-300 dark:border-slate-700 text-xs text-slate-800 dark:text-slate-200 flex items-center gap-1.5 font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                    >
                      <Download className="w-3.5 h-3.5" />
                      导出 8D 报告
                    </a>
                  </div>

                  <p className="text-sm text-slate-800 dark:text-slate-200 leading-relaxed bg-slate-50 dark:bg-slate-950/80 border border-slate-200 dark:border-slate-800 rounded-lg p-3.5">
                    {report.executive_summary}
                  </p>

                  {(report.root_cause_hypotheses || []).length > 0 && (
                    <div>
                      <h4 className="text-xs font-semibold text-slate-600 dark:text-slate-400 uppercase tracking-wider mb-2">
                        根因假设与跨系统联动
                      </h4>
                      <div className="space-y-2">
                        {report.root_cause_hypotheses.map((h, i) => (
                          <div key={i} className="bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded-lg p-3">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="text-xs font-bold text-amber-700 dark:text-amber-300">
                                #{i + 1} {h.step_id} / {h.tool_id} / {h.chamber_id}
                              </span>
                              <div className="flex flex-wrap items-center gap-1.5">
                                {(h.evidence_ids || []).map((eid) => (
                                  <span
                                    key={eid}
                                    className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-medium ${
                                      eid.startsWith("FDC-")
                                        ? "bg-sky-100 text-sky-800 dark:bg-sky-500/20 dark:text-sky-300"
                                        : "bg-indigo-100 text-indigo-800 dark:bg-indigo-500/20 dark:text-indigo-300"
                                    }`}
                                  >
                                    {eid}
                                  </span>
                                ))}
                                {mappedFdcTools.has(String(h.tool_id || "").trim().toUpperCase()) && (
                                  <button
                                    type="button"
                                    onClick={() => setFdcDrawerTarget(h)}
                                    className="px-2 py-0.5 rounded-md bg-sky-600 hover:bg-sky-500 text-white text-[11px] font-medium flex items-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:ring-offset-white dark:focus-visible:ring-offset-slate-900"
                                  >
                                    <Link2 className="w-3 h-3" />
                                    FDC 波形证据
                                  </button>
                                )}
                              </div>
                            </div>
                            <p className="text-xs text-slate-700 dark:text-slate-300 mt-1.5 leading-relaxed">{h.rationale}</p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {report.eight_d_draft && (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                      <div className="bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded-lg p-3">
                        <div className="font-semibold text-slate-800 dark:text-slate-200 mb-1">D3 临时围堵措施</div>
                        <ul className="list-disc list-inside space-y-1 text-slate-700 dark:text-slate-300">
                          {(report.eight_d_draft.d3_containment || []).map((x, idx) => <li key={idx}>{x}</li>)}
                        </ul>
                      </div>
                      <div className="bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded-lg p-3">
                        <div className="font-semibold text-slate-800 dark:text-slate-200 mb-1">D5 永久纠正措施</div>
                        <ul className="list-disc list-inside space-y-1 text-slate-700 dark:text-slate-300">
                          {(report.eight_d_draft.d5_corrective_actions || []).map((x, idx) => <li key={idx}>{x}</li>)}
                        </ul>
                      </div>
                    </div>
                  )}

                  {/* YMS Multi-turn Follow-up */}
                  {doneData?.analysis_id && reviewStatus !== "fast_pass" && (
                    <div className="pt-3 border-t border-slate-200 dark:border-slate-800 space-y-2">
                      <div className="text-xs font-semibold text-slate-700 dark:text-slate-300 flex items-center gap-1">
                        <MessageSquare className="w-3.5 h-3.5 text-indigo-500" />
                        基于当前证据链继续追问
                      </div>
                      {ymsFollowups.map((f, i) => (
                        <div key={i} className="text-xs bg-slate-50 dark:bg-slate-950 rounded-lg p-2.5 border border-slate-200 dark:border-slate-800 space-y-1">
                          <div className="font-semibold text-indigo-700 dark:text-indigo-300">问：{f.q}</div>
                          <div className="text-slate-700 dark:text-slate-300 whitespace-pre-wrap">
                            <InlineBoldText text={f.a} />
                          </div>
                        </div>
                      ))}
                      <div className="flex gap-2">
                        <input
                          id="yms-followup-input"
                          name="yms-followup-input"
                          aria-label="基于当前证据链继续追问"
                          value={ymsFollowupInput}
                          onChange={(e) => setYmsFollowupInput(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" && !e.nativeEvent.isComposing && !ymsFollowupBusy) {
                              e.preventDefault();
                              handleYmsFollowup();
                            }
                          }}
                          placeholder="例如：更换聚焦环前能否先临时调整边缘工艺参数过渡？"
                          className="flex-1 min-w-0 bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-lg px-2.5 py-1 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-500 dark:placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus-visible:ring-indigo-500"
                        />
                        <button
                          type="button"
                          onClick={handleYmsFollowup}
                          disabled={ymsFollowupBusy || !ymsFollowupInput.trim()}
                          className="px-3 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 dark:bg-indigo-600 dark:hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-medium shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:ring-offset-white dark:focus-visible:ring-offset-slate-900"
                        >
                          {ymsFollowupBusy ? "追问中..." : "追问"}
                        </button>
                      </div>
                    </div>
                  )}

                  <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-200 dark:border-slate-800 text-[11px] text-slate-600 dark:text-slate-400">
                    <div className="flex flex-wrap items-center gap-1">
                      <ShieldCheck className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
                      <span>已校验引用:</span>
                      {(report.cited_evidence_ids || []).map((eid) => (
                        <span key={eid} className="px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-800 dark:text-slate-200 font-mono">
                          {eid}
                        </span>
                      ))}
                    </div>
                    {doneData?.usage && (
                      <span>
                        LLM: {doneData.usage.llm_calls}次 · VLM: {doneData.usage.vlm_calls}次 · Tokens: {doneData.usage.total_tokens}
                        {doneData.usage.estimated_cost_cny != null ? ` · 约 ¥${doneData.usage.estimated_cost_cny}` : ""} · {doneData.usage.total_latency_ms}ms
                      </span>
                    )}
                  </div>

                  {reviewStatus !== "fast_pass" && (
                    <div className="pt-3 border-t border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2">
                      <div className="text-xs text-slate-600 dark:text-slate-300">
                        HITL 复核状态：
                        <span className="font-semibold text-indigo-700 dark:text-indigo-300 ml-1">
                          {REVIEW_STATUS_ZH[reviewStatus] || reviewStatus}
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => handleReview("confirmed")}
                          disabled={reviewBusy || reviewStatus === "confirmed"}
                          className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-semibold flex items-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:ring-offset-white dark:focus-visible:ring-offset-slate-900"
                        >
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          {reviewBusy ? "提交中..." : "确认归因并沉淀案例"}
                        </button>
                        <button
                          ref={rejectTriggerRef}
                          type="button"
                          aria-expanded={showRejectBox}
                          aria-controls="yms-workbench-reject-panel"
                          onClick={() => setShowRejectBox((v) => !v)}
                          disabled={reviewBusy || reviewStatus === "rejected"}
                          className="px-3 py-1.5 rounded-lg bg-white dark:bg-slate-800 hover:bg-red-50 dark:hover:bg-red-900/60 disabled:opacity-50 disabled:cursor-not-allowed border border-slate-300 dark:border-slate-700 text-xs text-slate-700 dark:text-slate-200 flex items-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                        >
                          <XCircle className="w-3.5 h-3.5" />
                          驳回
                        </button>
                      </div>
                      {reviewFeedback.text && (
                        <div
                          role="status"
                          aria-live="polite"
                          className={`w-full p-2.5 rounded-lg border text-xs flex flex-wrap items-center justify-between gap-2 ${
                            reviewFeedback.isRejected
                              ? "bg-amber-50 dark:bg-amber-950/30 border-amber-200 dark:border-amber-500/30 text-amber-800 dark:text-amber-200"
                              : "bg-emerald-50 dark:bg-emerald-950/30 border-emerald-200 dark:border-emerald-500/30 text-emerald-800 dark:text-emerald-200"
                          }`}
                        >
                          <span>{reviewFeedback.text}</span>
                          {reviewFeedback.caseId && (
                            <button
                              type="button"
                              onClick={() => {
                                focusCaseSeqRef.current += 1;
                                setFocusCaseTarget({
                                  caseId: reviewFeedback.caseId,
                                  seq: focusCaseSeqRef.current,
                                });
                                setYmsSubTab("kb_cases");
                                refreshCases();
                              }}
                              className={`px-2 py-0.5 rounded bg-white dark:bg-slate-900 border text-[11px] font-semibold shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                                reviewFeedback.isRevokedCase
                                  ? "border-amber-300 dark:border-amber-600 text-amber-800 dark:text-amber-300 hover:bg-amber-100 dark:hover:bg-amber-900/40"
                                  : "border-emerald-300 dark:border-emerald-600 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-100 dark:hover:bg-emerald-900/40"
                              }`}
                            >
                              {reviewFeedback.isRevokedCase
                                ? `前往案例库查看/恢复 ${reviewFeedback.caseId}`
                                : `前往案例库查看 ${reviewFeedback.caseId}`}
                            </button>
                          )}
                        </div>
                      )}
                      {showRejectBox && (
                        <div
                          id="yms-workbench-reject-panel"
                          role="region"
                          aria-label="提交驳回标注确认"
                          className="w-full mt-2 pt-2 border-t border-red-200 dark:border-red-900/50 flex flex-wrap items-center gap-2"
                        >
                          <select
                            ref={rejectSelectRef}
                            id="yms-reject-reason"
                            name="yms-reject-reason"
                            aria-label="选择驳回原因"
                            value={rejectReason}
                            onChange={(e) => setRejectReason(e.target.value)}
                            className="w-full sm:w-auto max-w-full bg-white dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded px-2 py-1 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus-visible:ring-indigo-500"
                          >
                            <option value="视觉误判">视觉误判</option>
                            <option value="共性归因偏差">共性归因偏差</option>
                            <option value="SQL下钻逻辑偏差">SQL下钻逻辑偏差</option>
                            <option value="工艺建议不准确">工艺建议不准确</option>
                          </select>
                          <button
                            type="button"
                            disabled={reviewBusy}
                            onClick={() => handleReview("rejected")}
                            className="px-3 py-1 rounded bg-red-600 hover:bg-red-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:ring-offset-white dark:focus-visible:ring-offset-slate-900"
                          >
                            提交驳回标注
                          </button>
                          <button
                            type="button"
                            onClick={() => closeWorkbenchRejectBox(true)}
                            className="px-2 py-1 rounded text-xs text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                          >
                            取消
                          </button>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              ) : !running ? (
                <div className="bg-white dark:bg-slate-900/60 border border-dashed border-slate-300 dark:border-slate-800 rounded-xl p-10 text-center text-sm text-slate-600 dark:text-slate-400">
                  点击顶部 <span className="font-semibold text-indigo-600 dark:text-indigo-300">「① 边缘环异常 (YMS+FDC联动)」</span> 即可体验完整的晶圆良率归因 + 跨服务 FDC 机台传感器证据联动！
                </div>
              ) : null}

              {(toolCalls.length > 0 || verifyEvents.length > 0) && (
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm">
                  <h3 className="text-xs font-semibold text-slate-800 dark:text-slate-200 mb-3 flex items-center gap-1.5">
                    <FileCode2 className="w-3.5 h-3.5 text-indigo-500" />
                    Agent 实时推理与跨服务工具轨迹（{toolCalls.length} 次调用 · 点击可展开详情）
                  </h3>
                  <div className="space-y-2.5 max-h-[420px] overflow-y-auto pr-1">
                    {toolCalls.map((tc, idx) => (
                      <ToolCallCard key={idx} tc={tc} />
                    ))}
                    {verifyEvents.map((v, idx) => (
                      <div
                        key={`v-${idx}`}
                        className={`rounded-lg p-2.5 text-xs border ${
                          v.passed
                            ? "bg-emerald-50 border-emerald-300 text-emerald-800 dark:bg-emerald-950/30 dark:border-emerald-500/30 dark:text-emerald-300"
                            : "bg-amber-50 border-amber-300 text-amber-800 dark:bg-amber-950/30 dark:border-amber-500/30 dark:text-amber-200"
                        }`}
                      >
                        证据链校验：
                        {v.passed
                          ? "通过（Schema 与引用 ID 全部真实有效）"
                          : `第 ${v.attempt} 次未通过，触发有界自修复：${(v.errors || []).join("; ")}`}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </section>
          </div>
          </div>
        </div>
        </main>
      </div>

      <FdcDrawer
        target={fdcDrawerTarget}
        onClose={() => setFdcDrawerTarget(null)}
        onOpenFullFdc={(wid) => {
          if (wid) {
            setFdcTargetWaferId(wid);
            setFdcJumpSeq((n) => n + 1);
          }
          setActiveView("fdc");
        }}
      />
    </div>
  );
}
