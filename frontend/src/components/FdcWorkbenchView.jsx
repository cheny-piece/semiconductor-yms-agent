import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArchiveRestore,
  Ban,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  FileCode2,
  Layers,
  MessageSquare,
  Pin,
  Play,
  RefreshCw,
  Search,
  Settings,
  ShieldAlert,
  Sparkles,
  Square,
  Upload,
  Waves,
  XCircle,
  Zap,
} from "lucide-react";
import { InlineBoldText } from "../utils/formatText.jsx";
import { encodeUtf8ToBase64 } from "../utils/base64.js";
import { readHttpError } from "../utils/httpError.js";
import { sanitizeWaveformPoints } from "../utils/waveformSanitize.js";
import { readSseStream } from "../utils/sse.js";
import { buildLocalFdcCsvPreview } from "../utils/fdcCsvPreview.js";
import { resolveNextTabIndex } from "../utils/tablistNav.js";
import { shouldHandleChildEscape } from "../utils/focusTrap.js";
import {
  createEmptyFdcErrors,
  setScopedFdcError,
  clearScopedFdcErrors,
  getActiveFdcErrorEntries,
} from "../utils/fdcErrorState.js";
import {
  buildFdcReviewFeedback,
  mergeFdcUploadDetectDetail,
} from "../utils/caseFeedback.js";
import {
  SUBSYSTEM_ZH,
  SHAPE_ZH,
  toFiniteNumber,
  formatFiniteNumber,
  formatZScore,
  computeZBarPercent,
  clampPercent,
  resolveFdcPresetMode,
  formatDiagnosisItem,
  formatDiagnosisFallbackSummary,
  hasStructuredDiagnosisContent,
  resolveRecommendedActions,
} from "../utils/fdcFormat.js";

const MODE_ZH = {
  react_agent: "ReAct 自主工具推理",
  agent: "Agent 自主推理",
  llm: "大模型推理",
  rule_fallback: "离线规则兜底",
  offline_fallback: "离线规则兜底",
  deterministic_fallback: "确定性规则兜底",
  fast_pass: "0-Token 快速放行",
  anomaly: "检出异常",
  normal: "运行正常",
  insufficient_evidence: "证据不足",
};

const FDC_PRESETS = [
  { label: "压力闭环 l2918", waferId: "l2918", q: "分析腔室压力闭环与节流阀异常根因", cls: "border-indigo-300 bg-indigo-50 text-indigo-800 hover:bg-indigo-100 dark:border-indigo-500/40 dark:bg-indigo-500/15 dark:text-indigo-200 dark:hover:bg-indigo-500/25" },
  { label: "RF异常 l3118", waferId: "l3118", q: "分析 RF 功率/匹配器与 RFM/OES 异常根因", cls: "border-purple-300 bg-purple-50 text-purple-800 hover:bg-purple-100 dark:border-purple-500/40 dark:bg-purple-500/15 dark:text-purple-200 dark:hover:bg-purple-500/25" },
  { label: "正常参考 l2901", waferId: "l2901", q: "确认该片晶圆是否健康正常", cls: "border-emerald-300 bg-emerald-50 text-emerald-800 hover:bg-emerald-100 dark:border-emerald-500/40 dark:bg-emerald-500/15 dark:text-emerald-200 dark:hover:bg-emerald-500/25" },
];

const FDC_KB_QUICK_TAGS = ["Pressure", "Vat Valve", "RF 匹配", "He Press", "OES 光谱"];

function cleanMdText(raw) {
  return String(raw || "")
    .replace(/^#{1,4}\s+\[[^\]]+\]\s*/gm, "")
    .replace(/^#{1,4}\s+/gm, "")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .trim();
}

const QUESTION_PRESETS = [
  { label: "🔍 综合根因", text: "请结合多模态波形、PCA T²/SPE 与因果拓扑，定位上游根因部件并给出排障步骤。" },
  { label: "🧭 压力/节流阀", text: "重点排查腔室压力闭环、节流阀（Vat Valve）与气体流量耦合异常。" },
  { label: "⚡ RF/OES", text: "重点排查 RF 功率/匹配器电容与 RFM/OES 等离子体异常。" },
];

function fmtAxis(v, span) {
  const clean = Math.abs(v) < 1e-9 ? 0 : v;
  if (span < 5) return clean.toFixed(2);
  if (span < 50) return clean.toFixed(1);
  return clean.toFixed(0);
}

function WaveformCard({ name, points, isDark, highlight }) {
  const sanitized = sanitizeWaveformPoints(points);
  if (!sanitized) return null;
  const { points: sorted, minY, maxY, spanY } = sanitized;
  const W = 420;
  const H = 135;
  const pad = { l: 42, r: 10, t: 10, b: 20 };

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
    <div
      className={`bg-white dark:bg-slate-900 rounded-xl p-3 shadow-sm border transition ${
        highlight ? "border-indigo-500 ring-2 ring-indigo-500/20" : "border-slate-200 dark:border-slate-800"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-1 mb-1.5">
        <span className="text-xs font-bold font-mono text-slate-800 dark:text-slate-100 break-all">{name}</span>
        <span className="text-[10px] text-slate-600 dark:text-slate-400">红=当前 · 绿虚=基线 (±2σ)</span>
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`${name} 传感器波形与 ±2σ 基线`}
        className="w-full h-36"
      >
        <rect
          x={pad.l}
          y={pad.t}
          width={W - pad.l - pad.r}
          height={H - pad.t - pad.b}
          fill={isDark ? "#020617" : "#f8fafc"}
          rx="4"
        />
        <path d={bandPath} fill={isDark ? "rgba(16,185,129,0.16)" : "rgba(16,185,129,0.18)"} />
        <path d={refPath} fill="none" stroke="#10b981" strokeWidth="1.3" strokeDasharray="4 3" />
        <path d={valPath} fill="none" stroke="#ef4444" strokeWidth="1.8" />
        <text x={pad.l - 4} y={pad.t + 8} textAnchor="end" fontSize="9" fill={isDark ? "#94a3b8" : "#475569"}>
          {fmtAxis(maxY, spanY)}
        </text>
        <text x={pad.l - 4} y={H - pad.b} textAnchor="end" fontSize="9" fill={isDark ? "#94a3b8" : "#475569"}>
          {fmtAxis(minY, spanY)}
        </text>
        <text x={pad.l} y={H - 5} fontSize="9" fill={isDark ? "#94a3b8" : "#475569"}>
          t={Number(sorted[0].time ?? 0).toFixed(0)}s
        </text>
        <text x={W - pad.r} y={H - 5} textAnchor="end" fontSize="9" fill={isDark ? "#94a3b8" : "#475569"}>
          t={Number(sorted[sorted.length - 1].time ?? sorted.length).toFixed(0)}s
        </text>
      </svg>
    </div>
  );
}

export default function FdcWorkbenchView({
  isDark,
  active,
  modalBlocked = false,
  targetWaferId,
  targetJumpSeq = 0,
}) {
  const [subTab, setSubTab] = useState("diagnose");
  const [initialized, setInitialized] = useState(false);
  const [alarms, setAlarms] = useState([]);
  const [selectedWafer, setSelectedWafer] = useState("");
  const [waferReloadTick, setWaferReloadTick] = useState(0);
  const [uploadedWafer, setUploadedWafer] = useState(null);
  const [detail, setDetail] = useState(null);
  const [extraChannel, setExtraChannel] = useState(null);
  const [selectedChannelVar, setSelectedChannelVar] = useState("");
  const [question, setQuestion] = useState(QUESTION_PRESETS[0].text);

  const [loading, setLoading] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [stageMsg, setStageMsg] = useState("");
  const [toolTrace, setToolTrace] = useState([]);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [errors, setErrors] = useState(() => createEmptyFdcErrors());
  const setScopedErr = (scope, message) =>
    setErrors((prev) => setScopedFdcError(prev, scope, message));
  const clearScopedErrs = (scopes) =>
    setErrors((prev) => clearScopedFdcErrors(prev, scopes));

  const [followupInput, setFollowupInput] = useState("");
  const [followupBusy, setFollowupBusy] = useState(false);
  const [followups, setFollowups] = useState([]);
  const [reviewNote, setReviewNote] = useState("已核对波形与因果链，结论准确。");
  const [reviewMsg, setReviewMsg] = useState({ text: "", isError: false, isRejected: false });
  const [reviewDecision, setReviewDecision] = useState("");
  const [promotedCaseId, setPromotedCaseId] = useState("");
  const [reviewBusy, setReviewBusy] = useState(false);
  const [promoteBusy, setPromoteBusy] = useState(false);

  const [kbQuery, setKbQuery] = useState("Pressure Vat Valve 闭环");
  const [kbHits, setKbHits] = useState([]);
  const [kbLoading, setKbLoading] = useState(false);
  const [kbError, setKbError] = useState("");
  const [kbSearched, setKbSearched] = useState(false);
  const [kbSettingsLoading, setKbSettingsLoading] = useState(false);
  const [kbSettingsError, setKbSettingsError] = useState("");
  const [fdcCases, setFdcCases] = useState([]);
  const [fdcRevokedCases, setFdcRevokedCases] = useState([]);
  const [fdcCasesConnected, setFdcCasesConnected] = useState(true);
  const [fdcCasesError, setFdcCasesError] = useState("");
  const [fdcCaseTab, setFdcCaseTab] = useState("active");
  const [fdcCaseFilter, setFdcCaseFilter] = useState("");
  const [showAllFdcCases, setShowAllFdcCases] = useState(false);
  const [expandedFdcCase, setExpandedFdcCase] = useState(null);
  const [fdcRevokeTarget, setFdcRevokeTarget] = useState(null);
  const [fdcRevokeReason, setFdcRevokeReason] = useState("误操作沉淀或结论已过时");
  const [fdcCaseBusy, setFdcCaseBusy] = useState(false);
  const [fdcCaseMsg, setFdcCaseMsg] = useState({ text: "", isError: false });
  const [fdcSettings, setFdcSettings] = useState(null);
  const [auditSummary, setAuditSummary] = useState(null);
  const [settingsBusy, setSettingsBusy] = useState(false);
  const [settingsMsg, setSettingsMsg] = useState({ text: "", isError: false });

  const fileInputRef = useRef(null);
  const abortRef = useRef(null);
  const streamingWaferRef = useRef(null);
  const pendingUploadRollbackRef = useRef(null);
  const selectedWaferRef = useRef(selectedWafer);
  selectedWaferRef.current = selectedWafer;
  const detailRef = useRef(detail);
  detailRef.current = detail;
  const streamingRef = useRef(streaming);
  streamingRef.current = streaming;
  const analysisResultRef = useRef(analysisResult);
  analysisResultRef.current = analysisResult;
  const uploadedWaferRef = useRef(uploadedWafer);
  uploadedWaferRef.current = uploadedWafer;
  const promotedCaseIdRef = useRef(promotedCaseId);
  promotedCaseIdRef.current = promotedCaseId;
  const targetWaferIdRef = useRef(targetWaferId);
  targetWaferIdRef.current = targetWaferId;
  const skipNextWaferResetRef = useRef(null);
  const preserveAnalysisOnNextDetailReloadRef = useRef(null);
  const detailAbortRef = useRef(null);
  const channelAbortRef = useRef(null);
  const uploadDetailAbortRef = useRef(null);
  const kbSettingsAbortRef = useRef(null);
  const settingsSaveAbortRef = useRef(null);
  const followupAbortRef = useRef(null);
  const reviewAbortRef = useRef(null);
  const promoteAbortRef = useRef(null);
  const kbSearchAbortRef = useRef(null);
  const alarmsAbortRef = useRef(null);
  const fdcRevokeTriggerRefs = useRef({});
  const fdcRevokeInputRef = useRef(null);
  const fdcTabRefs = useRef([]);
  const fdcCaseBusyRef = useRef(false);
  const followupBusyRef = useRef(false);
  const reviewPromoteBusyRef = useRef(false);
  const settingsBusyRef = useRef(false);

  const abortAnalysisActions = () => {
    if (followupAbortRef.current) {
      followupAbortRef.current.abort();
      followupAbortRef.current = null;
    }
    if (reviewAbortRef.current) {
      reviewAbortRef.current.abort();
      reviewAbortRef.current = null;
    }
    if (promoteAbortRef.current) {
      promoteAbortRef.current.abort();
      promoteAbortRef.current = null;
    }
    followupBusyRef.current = false;
    reviewPromoteBusyRef.current = false;
    setFollowupBusy(false);
    setReviewBusy(false);
    setPromoteBusy(false);
  };

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      detailAbortRef.current?.abort();
      channelAbortRef.current?.abort();
      uploadDetailAbortRef.current?.abort();
      kbSettingsAbortRef.current?.abort();
      settingsSaveAbortRef.current?.abort();
      followupAbortRef.current?.abort();
      reviewAbortRef.current?.abort();
      promoteAbortRef.current?.abort();
      kbSearchAbortRef.current?.abort();
      alarmsAbortRef.current?.abort();
    };
  }, []);

  const closeFdcRevokePopover = (chunkId, restoreFocus = false) => {
    setFdcRevokeTarget(null);
    if (restoreFocus && chunkId) {
      window.setTimeout(() => {
        const btn = fdcRevokeTriggerRefs.current[chunkId];
        if (btn && btn.isConnected && btn.getClientRects().length > 0) {
          btn.focus({ preventScroll: true });
        }
      }, 0);
    }
  };

  const fdcRevokeVisible = Boolean(active && subTab === "kb_settings" && fdcRevokeTarget);
  const fdcRevokeInteractive = shouldHandleChildEscape({
    active: fdcRevokeVisible,
    hasTarget: Boolean(fdcRevokeTarget),
    modalBlocked,
  });

  useEffect(() => {
    if (!fdcRevokeVisible) return undefined;
    if (!fdcRevokeInteractive) return undefined;
    const t = window.setTimeout(() => {
      fdcRevokeInputRef.current?.focus({ preventScroll: true });
    }, 0);
    return () => window.clearTimeout(t);
  }, [fdcRevokeVisible, fdcRevokeInteractive, fdcRevokeTarget]);

  useEffect(() => {
    if (!fdcRevokeVisible) return undefined;
    if (!fdcRevokeInteractive) return undefined;
    const onKeyDown = (e) => {
      if (e.key !== "Escape" || e.isComposing) return;
      e.preventDefault();
      closeFdcRevokePopover(fdcRevokeTarget, true);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [fdcRevokeVisible, fdcRevokeInteractive, fdcRevokeTarget]);

  const loadAlarms = () => {
    if (alarmsAbortRef.current) {
      alarmsAbortRef.current.abort();
    }
    const controller = new AbortController();
    alarmsAbortRef.current = controller;
    setLoading(true);
    setScopedErr("alarms", "");
    fetch("/fdc-proxy/api/alarms", { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok) throw new Error(await readHttpError(r));
        return r.json();
      })
      .then((list) => {
        if (alarmsAbortRef.current !== controller) return;
        const safeList = Array.isArray(list) ? list : [];
        setAlarms(safeList);
        if (safeList.length > 0 && !selectedWaferRef.current && !targetWaferIdRef.current) {
          setSelectedWafer((prev) => prev || safeList[0].wafer_id);
        }
      })
      .catch((e) => {
        if (e.name !== "AbortError" && alarmsAbortRef.current === controller) {
          setScopedErr("alarms", `无法连接 FDC 服务: ${e.message}`);
        }
      })
      .finally(() => {
        if (alarmsAbortRef.current === controller) {
          alarmsAbortRef.current = null;
          setLoading(false);
        }
      });
  };

  const loadKbAndSettings = async () => {
    if (kbSettingsAbortRef.current) {
      kbSettingsAbortRef.current.abort();
    }
    const controller = new AbortController();
    kbSettingsAbortRef.current = controller;
    setKbSettingsLoading(true);
    setKbSettingsError("");
    try {
      const fetchJson = async (url, label) => {
        const r = await fetch(url, { signal: controller.signal });
        if (!r.ok) {
          throw new Error(`${label}（${await readHttpError(r)}）`);
        }
        return r.json();
      };
      const [casesRes, settingsRes, auditRes] = await Promise.allSettled([
        fetchJson("/api/hub/fdc/cases", "案例列表"),
        fetchJson("/fdc-proxy/api/settings", "阈值配置"),
        fetchJson("/fdc-proxy/api/audit/summary", "审计指标"),
      ]);
      if (kbSettingsAbortRef.current !== controller) return;
      const errors = [];
      if (casesRes.status === "fulfilled") {
        const d = casesRes.value || {};
        const connected = d.fdc_connected !== false;
        setFdcCasesConnected(connected);
        setFdcCasesError(connected ? "" : d.fdc_error || "FDC 服务当前不可达，暂无法同步生效案例");
        setFdcCases((d.active || []).slice().reverse());
        setFdcRevokedCases(d.revoked || []);
        if (!connected) {
          errors.push(`生效案例同步异常（${d.fdc_error || "FDC 服务不可达"}）`);
        }
      } else if (casesRes.reason?.name !== "AbortError") {
        setFdcCasesConnected(false);
        setFdcCasesError(casesRes.reason?.message || "案例列表加载失败");
        errors.push(casesRes.reason?.message || "案例列表加载失败");
      }
      if (settingsRes.status === "fulfilled") {
        setFdcSettings(settingsRes.value);
      } else if (settingsRes.reason?.name !== "AbortError") {
        errors.push(settingsRes.reason?.message || "阈值配置加载失败");
      }
      if (auditRes.status === "fulfilled") {
        setAuditSummary(auditRes.value);
      } else if (auditRes.reason?.name !== "AbortError") {
        errors.push(auditRes.reason?.message || "审计指标加载失败");
      }
      if (errors.length > 0) {
        setKbSettingsError(`FDC 知识库/配置加载异常：${errors.join("；")}`);
      }
    } catch (e) {
      if (e.name !== "AbortError" && kbSettingsAbortRef.current === controller) {
        setKbSettingsError(`FDC 知识库/配置加载异常：${e.message}`);
      }
    } finally {
      if (kbSettingsAbortRef.current === controller) {
        kbSettingsAbortRef.current = null;
        setKbSettingsLoading(false);
      }
    }
  };

  const handleFdcRevoke = async (chunkId) => {
    if (fdcCaseBusy) return;
    if (fdcCaseBusyRef.current) return;
    fdcCaseBusyRef.current = true;
    setFdcCaseBusy(true);
    setFdcCaseMsg({ text: "", isError: false });
    try {
      const r = await fetch(`/api/hub/fdc/cases/${encodeURIComponent(chunkId)}/revoke`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reason: fdcRevokeReason.trim() || "误操作或结论已过时" }),
      });
      if (r.ok) {
        setFdcCaseMsg({
          text: `已作废并从 FDC 检索索引中热摘除 ${chunkId}（已保留归档快照，可随时一键恢复）。`,
          isError: false,
        });
        setFdcRevokeTarget(null);
        await Promise.all([
          loadKbAndSettings(),
          kbSearched ? handleKbSearch(kbQuery) : Promise.resolve(),
        ]);
      } else {
        setFdcCaseMsg({ text: `作废失败：${await readHttpError(r)}`, isError: true });
      }
    } catch (e) {
      setFdcCaseMsg({ text: `作废请求异常：${e.message}`, isError: true });
    } finally {
      fdcCaseBusyRef.current = false;
      setFdcCaseBusy(false);
    }
  };

  const handleFdcRestore = async (chunkId) => {
    if (fdcCaseBusy) return;
    if (fdcCaseBusyRef.current) return;
    fdcCaseBusyRef.current = true;
    setFdcCaseBusy(true);
    setFdcCaseMsg({ text: "", isError: false });
    try {
      const r = await fetch(`/api/hub/fdc/cases/${encodeURIComponent(chunkId)}/restore`, {
        method: "POST",
      });
      if (r.ok) {
        setFdcCaseMsg({
          text: `已将 ${chunkId} 写回 FDC 知识库并热重建索引，恢复生效。`,
          isError: false,
        });
        await Promise.all([
          loadKbAndSettings(),
          kbSearched ? handleKbSearch(kbQuery) : Promise.resolve(),
        ]);
      } else {
        setFdcCaseMsg({ text: `恢复失败：${await readHttpError(r)}`, isError: true });
      }
    } catch (e) {
      setFdcCaseMsg({ text: `恢复请求异常：${e.message}`, isError: true });
    } finally {
      fdcCaseBusyRef.current = false;
      setFdcCaseBusy(false);
    }
  };

  // Lazy Keep-Alive: only initialize FDC data when user first visits FDC view
  useEffect(() => {
    if (active && !initialized) {
      setInitialized(true);
      loadAlarms();
      loadKbAndSettings();
    }
  }, [active, initialized]);

  // Honor cross-service wafer jump from YMS FdcDrawer (including repeated jumps to same wafer)
  useEffect(() => {
    if (targetWaferId) {
      skipNextWaferResetRef.current = null;
      setSelectedWafer(targetWaferId);
      setWaferReloadTick((t) => t + 1);
      setSubTab("diagnose");
    }
  }, [targetWaferId, targetJumpSeq]);

  useEffect(() => {
    if (!selectedWafer) return;
    if (skipNextWaferResetRef.current && skipNextWaferResetRef.current === selectedWafer) {
      skipNextWaferResetRef.current = null;
      return undefined;
    }
    const preserveAnalysisState = Boolean(
      preserveAnalysisOnNextDetailReloadRef.current &&
        preserveAnalysisOnNextDetailReloadRef.current === selectedWafer
    );
    preserveAnalysisOnNextDetailReloadRef.current = null;
    if (!preserveAnalysisState) {
      abortAnalysisActions();
    }
    if (channelAbortRef.current) {
      channelAbortRef.current.abort();
      channelAbortRef.current = null;
    }
    if (uploadDetailAbortRef.current) {
      uploadDetailAbortRef.current.abort();
      uploadDetailAbortRef.current = null;
    }
    const isSameStreamingWafer = Boolean(
      abortRef.current && streamingWaferRef.current === selectedWafer
    );
    if (abortRef.current && !isSameStreamingWafer) {
      abortRef.current.abort();
      abortRef.current = null;
      streamingWaferRef.current = null;
      pendingUploadRollbackRef.current = null;
      setStreaming(false);
      setStageMsg("");
    }
    if (detailAbortRef.current) {
      detailAbortRef.current.abort();
    }
    const controller = new AbortController();
    detailAbortRef.current = controller;
    setDetailLoading(true);
    setDetail((prev) => (prev?.wafer_id === selectedWafer ? prev : null));
    setExtraChannel(null);
    setSelectedChannelVar("");
    if (!isSameStreamingWafer && !preserveAnalysisState) {
      clearScopedErrs(["detail", "channel", "analysis", "followup"]);
      setAnalysisResult(null);
      setToolTrace([]);
      setFollowups([]);
      setFollowupInput("");
      setReviewDecision("");
      setPromotedCaseId("");
      setReviewMsg({ text: "", isError: false, isRejected: false });
    } else {
      clearScopedErrs(["detail", "channel"]);
    }
    fetch(`/fdc-proxy/api/wafers/${encodeURIComponent(selectedWafer)}`, { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok) {
          throw new Error(await readHttpError(r));
        }
        return r.json();
      })
      .then((d) => {
        if (!controller.signal.aborted && detailAbortRef.current === controller) {
          setScopedErr("detail", "");
          setDetail(d);
        }
      })
      .catch((e) => {
        if (e.name !== "AbortError" && !controller.signal.aborted && detailAbortRef.current === controller) {
          setDetail(null);
          setScopedErr("detail", `加载晶圆失败: ${e.message}`);
        }
      })
      .finally(() => {
        if (detailAbortRef.current === controller) {
          detailAbortRef.current = null;
          setDetailLoading(false);
        }
      });
    return () => {
      controller.abort();
      if (detailAbortRef.current === controller) {
        detailAbortRef.current = null;
      }
    };
  }, [selectedWafer, waferReloadTick]);

  const inspectChannel = async (varName) => {
    if (channelAbortRef.current) {
      channelAbortRef.current.abort();
      channelAbortRef.current = null;
    }
    if (!varName) {
      setSelectedChannelVar("");
      setExtraChannel(null);
      setScopedErr("channel", "");
      return;
    }
    if (!selectedWafer) return;
    setSelectedChannelVar(varName);
    setScopedErr("channel", "");
    const controller = new AbortController();
    channelAbortRef.current = controller;
    try {
      const r = await fetch(
        `/fdc-proxy/api/wafers/${encodeURIComponent(selectedWafer)}/channel?var=${encodeURIComponent(varName)}`,
        { signal: controller.signal }
      );
      if (!r.ok) {
        throw new Error(await readHttpError(r));
      }
      const channelData = await r.json();
      if (channelAbortRef.current === controller) {
        setScopedErr("channel", "");
        setExtraChannel(channelData);
      }
    } catch (e) {
      if (e.name !== "AbortError" && channelAbortRef.current === controller) {
        setScopedErr("channel", `加载传感器通道失败: ${e.message}`);
      }
    } finally {
      if (channelAbortRef.current === controller) {
        channelAbortRef.current = null;
      }
    }
  };

  const cancelStreaming = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    streamingWaferRef.current = null;
    const hadPendingRollback = Boolean(pendingUploadRollbackRef.current);
    if (pendingUploadRollbackRef.current) {
      const rollback = pendingUploadRollbackRef.current;
      pendingUploadRollbackRef.current = null;
      rollback();
    }
    if (hadPendingRollback && uploadDetailAbortRef.current) {
      uploadDetailAbortRef.current.abort();
      uploadDetailAbortRef.current = null;
    }
    setStreaming(false);
    setStageMsg("");
    setScopedErr("analysis", "已手动中止 FDC 排障请求。");
  };

  const runSseAnalysis = async (waferIdOverride, questionOverride) => {
    const wid = waferIdOverride || selectedWafer;
    const q = questionOverride || question;
    if (!wid) return;
    abortAnalysisActions();
    if (uploadDetailAbortRef.current) {
      uploadDetailAbortRef.current.abort();
      uploadDetailAbortRef.current = null;
    }
    if (abortRef.current) abortRef.current.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    streamingWaferRef.current = wid;
    pendingUploadRollbackRef.current = null;
    const timeoutId = setTimeout(() => controller.abort(), 38000);
    let receivedTerminal = false;

    setStreaming(true);
    clearScopedErrs(["analysis", "followup"]);
    setToolTrace([]);
    setAnalysisResult(null);
    setFollowups([]);
    setFollowupInput("");
    setReviewDecision("");
    setPromotedCaseId("");
    setReviewMsg({ text: "", isError: false, isRejected: false });
    setStageMsg("正在连接 FDC SSE 推理流...");
    if (
      selectedWaferRef.current === wid &&
      (!detail || detail.is_local_preview || detail.wafer_id !== wid)
    ) {
      setWaferReloadTick((t) => t + 1);
    }

    try {
      const resp = await fetch("/fdc-proxy/api/analyses/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ wafer_id: wid, question: q }),
        signal: controller.signal,
      });
      if (!resp.ok) throw new Error(await readHttpError(resp));
      await readSseStream(
        resp,
        (_eventName, evt) => {
          if (abortRef.current !== controller || !evt || typeof evt !== "object") return;
          if (evt.stage === "detect") {
            setStageMsg(`确定性 FDC 检测完成：健康度 ${evt.health_index} · Top1 ${evt.top1}`);
          } else if (evt.stage === "retrieve") {
            setStageMsg(`混合 RAG 检索命中 ${evt.evidence_count} 条维修手册/案例证据...`);
          } else if (evt.stage === "generate") {
            setStageMsg("FDC 5 工具 Agent 正在自主求证与生成排障报告...");
          } else if (evt.stage === "tool_call") {
            setToolTrace((prev) => [...prev, evt]);
          } else if (evt.stage === "done") {
            receivedTerminal = true;
            setAnalysisResult(evt.result);
            setStageMsg("");
          } else if (evt.stage === "error") {
            receivedTerminal = true;
            setScopedErr("analysis", evt.message || "FDC 流式分析失败");
            setStageMsg("");
          }
        },
        () => abortRef.current !== controller
      );
      if (abortRef.current === controller && !receivedTerminal) {
        setScopedErr("analysis", "FDC 分析流提前中断，未收到完整排障结论，请重试。");
        setStageMsg("");
      }
    } catch (e) {
      if (abortRef.current !== controller) return;
      if (e.name === "AbortError") {
        setScopedErr("analysis", "FDC SSE 请求超时（>38s）或已取消，请稍后重试。");
      } else {
        setScopedErr("analysis", `FDC SSE 失败：${e.message}`);
      }
      setStageMsg("");
    } finally {
      clearTimeout(timeoutId);
      if (abortRef.current === controller) {
        abortRef.current = null;
        streamingWaferRef.current = null;
        setStreaming(false);
        setStageMsg("");
      }
    }
  };

  const handlePreset = (p) => {
    skipNextWaferResetRef.current = null;
    if (
      selectedWaferRef.current === p.waferId &&
      (!detail || detail.is_local_preview || detail.wafer_id !== p.waferId)
    ) {
      setWaferReloadTick((t) => t + 1);
    }
    setSelectedWafer(p.waferId);
    setQuestion(p.q);
    runSseAnalysis(p.waferId, p.q);
  };

  const handleUploadCsv = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 2 * 1024 * 1024) {
      setScopedErr("analysis", "CSV 文件大小超过 2MB 限制，请精简后重试。");
      e.target.value = "";
      return;
    }
    const reader = new FileReader();
    reader.onerror = () => {
      setScopedErr("analysis", "读取 CSV 文件失败，请检查文件状态后重试。");
    };
    reader.onload = async () => {
      const text = String(reader.result || "");
      const b64 = encodeUtf8ToBase64(text);
      const detailBeforeUpload = detailRef.current;
      const selectedWaferBeforeUpload = selectedWaferRef.current;
      let uploadAcceptedByServer = false;
      let receivedTerminal = false;
      let detectedUploadedWaferId = null;
      let syncedUploadDetailId = null;

      // 1. Abort any in-flight prior wafer detail/channel fetches, then show isolated local CSV preview (<5ms)
      const abortedInFlightDetail = Boolean(detailAbortRef.current);
      if (detailAbortRef.current) {
        detailAbortRef.current.abort();
        detailAbortRef.current = null;
        setDetailLoading(false);
      }
      if (channelAbortRef.current) {
        channelAbortRef.current.abort();
        channelAbortRef.current = null;
      }
      const localPreview = buildLocalFdcCsvPreview(text, file.name);
      const shouldRegisterRollback = Boolean(localPreview || abortedInFlightDetail);
      const rollbackUploadPreview = () => {
        if (!uploadAcceptedByServer && shouldRegisterRollback) {
          if (detailBeforeUpload) {
            setDetail(detailBeforeUpload);
          } else {
            setDetail(null);
            if (selectedWaferBeforeUpload && selectedWaferRef.current === selectedWaferBeforeUpload) {
              preserveAnalysisOnNextDetailReloadRef.current = selectedWaferBeforeUpload;
              setWaferReloadTick((t) => t + 1);
            }
          }
        }
        pendingUploadRollbackRef.current = null;
      };
      if (localPreview) {
        setExtraChannel(null);
        setSelectedChannelVar("");
        setDetail(localPreview);
      }
      pendingUploadRollbackRef.current = shouldRegisterRollback ? rollbackUploadPreview : null;

      const syncUploadedWaferFromServer = (uploadedId) => {
        const cleanId = typeof uploadedId === "string" ? uploadedId.trim() : "";
        if (!cleanId) return;
        setUploadedWafer({ wafer_id: cleanId, filename: file.name });
        if (selectedWaferRef.current !== cleanId) {
          skipNextWaferResetRef.current = cleanId;
          setSelectedWafer(cleanId);
        }
        if (syncedUploadDetailId === cleanId) return;
        if (uploadDetailAbortRef.current) {
          uploadDetailAbortRef.current.abort();
        }
        syncedUploadDetailId = cleanId;
        const detailController = new AbortController();
        uploadDetailAbortRef.current = detailController;
        fetch(`/fdc-proxy/api/wafers/${encodeURIComponent(cleanId)}`, {
          signal: detailController.signal,
        })
          .then((r) => (r.ok ? r.json() : null))
          .then((d) => {
            if (!detailController.signal.aborted && uploadDetailAbortRef.current === detailController && d) {
              setScopedErr("detail", "");
              setDetail(d);
            } else if (syncedUploadDetailId === cleanId && !detailController.signal.aborted && !d) {
              syncedUploadDetailId = null;
            }
          })
          .catch(() => {
            if (syncedUploadDetailId === cleanId && !detailController.signal.aborted) {
              syncedUploadDetailId = null;
            }
          })
          .finally(() => {
            if (uploadDetailAbortRef.current === detailController) {
              uploadDetailAbortRef.current = null;
            }
          });
      };

      // 2. Stream real SSE analysis from /fdc-proxy/api/uploads/analyze/stream
      abortAnalysisActions();
      if (uploadDetailAbortRef.current) {
        uploadDetailAbortRef.current.abort();
        uploadDetailAbortRef.current = null;
      }
      if (abortRef.current) abortRef.current.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      streamingWaferRef.current = null;
      const timeoutId = setTimeout(() => controller.abort(), 45000);

      setStreaming(true);
      setToolTrace([]);
      setAnalysisResult(null);
      setFollowups([]);
      setFollowupInput("");
      setReviewDecision("");
      setPromotedCaseId("");
      setReviewMsg({ text: "", isError: false, isRejected: false });
      setStageMsg(
        localPreview
          ? `已实时渲染 ${file.name} 曲线，正在流式执行 FDC 检测与排障...`
          : `正在上传 ${file.name} 并执行 FDC 检测与排障...`
      );
      clearScopedErrs(["analysis", "followup"]);
      try {
        const resp = await fetch("/fdc-proxy/api/uploads/analyze/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: file.name, content_base64: b64, question }),
          signal: controller.signal,
        });
        if (!resp.ok) throw new Error(await readHttpError(resp));
        await readSseStream(
          resp,
          (_eventName, evt) => {
            if (abortRef.current !== controller || !evt || typeof evt !== "object") return;
            if (evt.stage === "detect") {
              uploadAcceptedByServer = true;
              pendingUploadRollbackRef.current = null;
              const uploadedId = typeof evt.wafer_id === "string" ? evt.wafer_id.trim() : "";
              if (uploadedId) {
                detectedUploadedWaferId = uploadedId;
                streamingWaferRef.current = uploadedId;
              }
              setStageMsg(`上传检测完成：健康度 ${evt.health_index} · Top1 ${evt.top1}`);
              setDetail((prev) => mergeFdcUploadDetectDetail(prev, evt, file.name));
              if (uploadedId) {
                syncUploadedWaferFromServer(uploadedId);
              }
            } else if (evt.stage === "retrieve") {
              setStageMsg(`混合 RAG 检索命中 ${evt.evidence_count} 条维修手册/案例证据...`);
            } else if (evt.stage === "generate") {
              setStageMsg("FDC 5 工具 Agent 正在自主求证与生成排障报告...");
            } else if (evt.stage === "tool_call") {
              setToolTrace((prev) => [...prev, evt]);
            } else if (evt.stage === "done") {
              uploadAcceptedByServer = true;
              receivedTerminal = true;
              pendingUploadRollbackRef.current = null;
              setAnalysisResult(evt.result);
              const uploadedId = evt.result?.wafer_id || detectedUploadedWaferId;
              if (uploadedId) {
                syncUploadedWaferFromServer(uploadedId);
              }
              setStageMsg("");
            } else if (evt.stage === "error") {
              receivedTerminal = true;
              rollbackUploadPreview();
              setScopedErr("analysis", evt.message || "上传流式分析失败");
              setStageMsg("");
            }
          },
          () => abortRef.current !== controller
        );
        if (abortRef.current === controller && !receivedTerminal) {
          rollbackUploadPreview();
          setScopedErr("analysis", "上传分析流提前中断，未收到完整排障结论，请重试。");
          setStageMsg("");
        }
      } catch (ex) {
        if (abortRef.current !== controller) return;
        rollbackUploadPreview();
        if (ex.name === "AbortError") setScopedErr("analysis", "上传分析超时或已中止。");
        else setScopedErr("analysis", `CSV 上传分析失败: ${ex.message}`);
        setStageMsg("");
      } finally {
        clearTimeout(timeoutId);
        if (abortRef.current === controller) {
          abortRef.current = null;
          streamingWaferRef.current = null;
          pendingUploadRollbackRef.current = null;
          setStreaming(false);
          setStageMsg("");
        }
      }
    };
    reader.readAsText(file);
    e.target.value = "";
  };

  const handleFollowup = async () => {
    const aid = analysisResult?.id || analysisResult?.analysis_id;
    const q = followupInput.trim();
    if (followupBusy || !aid || !q) return;
    if (followupBusyRef.current) return;
    followupBusyRef.current = true;
    if (followupAbortRef.current) {
      followupAbortRef.current.abort();
    }
    const controller = new AbortController();
    followupAbortRef.current = controller;
    setFollowupBusy(true);
    setScopedErr("followup", "");
    try {
      const resp = await fetch(`/fdc-proxy/api/analyses/${encodeURIComponent(aid)}/followup`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
        signal: controller.signal,
      });
      if (!resp.ok) {
        throw new Error(await readHttpError(resp));
      }
      const data = await resp.json().catch(() => ({}));
      if (followupAbortRef.current !== controller) return;
      const answer = data.answer || data.reply;
      if (!answer) {
        throw new Error("FDC 服务未返回有效追问内容");
      }
      setFollowups((prev) => [...prev, { q, a: answer }]);
      setFollowupInput("");
    } catch (e) {
      if (e.name === "AbortError" || followupAbortRef.current !== controller) return;
      setScopedErr("followup", `追问失败: ${e.message}`);
    } finally {
      if (followupAbortRef.current === controller) {
        followupAbortRef.current = null;
        followupBusyRef.current = false;
        setFollowupBusy(false);
      }
    }
  };

  const handleReview = async (decision) => {
    const aid = analysisResult?.id || analysisResult?.analysis_id;
    if (reviewBusy || promoteBusy || !aid || reviewDecision === decision) return;
    if (reviewPromoteBusyRef.current) return;
    reviewPromoteBusyRef.current = true;
    if (reviewAbortRef.current) {
      reviewAbortRef.current.abort();
    }
    const controller = new AbortController();
    reviewAbortRef.current = controller;
    setReviewBusy(true);
    setReviewMsg({ text: "", isError: false, isRejected: false });
    try {
      const resp = await fetch(`/fdc-proxy/api/analyses/${encodeURIComponent(aid)}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision, note: reviewNote || "EE 复核确认" }),
        signal: controller.signal,
      });
      if (reviewAbortRef.current !== controller) return;
      if (resp.ok) {
        setReviewDecision(decision);
        const nextFeedback = buildFdcReviewFeedback(decision, promotedCaseIdRef.current);
        if (nextFeedback) {
          setReviewMsg(nextFeedback);
        }
        loadKbAndSettings();
      } else {
        setReviewMsg({ text: `复核失败：${await readHttpError(resp)}`, isError: true, isRejected: false });
      }
    } catch (e) {
      if (e.name === "AbortError" || reviewAbortRef.current !== controller) return;
      setReviewMsg({ text: `复核请求异常：${e.message}`, isError: true, isRejected: false });
    } finally {
      if (reviewAbortRef.current === controller) {
        reviewAbortRef.current = null;
        reviewPromoteBusyRef.current = false;
        setReviewBusy(false);
      }
    }
  };

  const handlePromoteCase = async () => {
    const aid = analysisResult?.id || analysisResult?.analysis_id;
    if (promoteBusy || reviewBusy || !aid || promotedCaseId || reviewDecision === "rejected") return;
    if (reviewPromoteBusyRef.current) return;
    reviewPromoteBusyRef.current = true;
    if (promoteAbortRef.current) {
      promoteAbortRef.current.abort();
    }
    const controller = new AbortController();
    promoteAbortRef.current = controller;
    setPromoteBusy(true);
    setReviewMsg({ text: "正在写入 FDC Case Memory 并热更新索引...", isError: false, isRejected: false });
    try {
      const resp = await fetch(`/fdc-proxy/api/analyses/${encodeURIComponent(aid)}/promote-case`, {
        method: "POST",
        signal: controller.signal,
      });
      if (promoteAbortRef.current !== controller) return;
      if (resp.ok) {
        const data = await resp.json().catch(() => ({}));
        if (promoteAbortRef.current !== controller) return;
        const createdId = String(data.chunk_id || data.title || "OK");
        setPromotedCaseId(createdId);
        setReviewMsg({
          text: `📌 已成功沉淀至 FDC Case Memory（${createdId}）！`,
          isError: false,
          isRejected: false,
        });
        await loadKbAndSettings();
      } else {
        setReviewMsg({ text: `沉淀未通过：${await readHttpError(resp)}`, isError: true, isRejected: false });
      }
    } catch (e) {
      if (e.name === "AbortError" || promoteAbortRef.current !== controller) return;
      setReviewMsg({ text: `沉淀请求异常：${e.message}`, isError: true, isRejected: false });
    } finally {
      if (promoteAbortRef.current === controller) {
        promoteAbortRef.current = null;
        reviewPromoteBusyRef.current = false;
        setPromoteBusy(false);
      }
    }
  };

  const handleKbSearch = async (overrideQuery) => {
    const q = (typeof overrideQuery === "string" ? overrideQuery : kbQuery).trim();
    if (!q) return;
    if (kbSearchAbortRef.current) {
      kbSearchAbortRef.current.abort();
    }
    const controller = new AbortController();
    kbSearchAbortRef.current = controller;
    setKbLoading(true);
    setKbSearched(true);
    setKbError("");
    try {
      const r = await fetch(`/fdc-proxy/api/knowledge/search?q=${encodeURIComponent(q)}&top_k=5`, {
        signal: controller.signal,
      });
      if (!r.ok) {
        throw new Error(await readHttpError(r));
      }
      const d = await r.json();
      if (kbSearchAbortRef.current === controller) {
        setKbHits(Array.isArray(d) ? d : d.results || d.hits || []);
      }
    } catch (e) {
      if (e.name !== "AbortError" && kbSearchAbortRef.current === controller) {
        setKbError(`FDC 知识检索失败：${e.message}`);
      }
    } finally {
      if (kbSearchAbortRef.current === controller) {
        kbSearchAbortRef.current = null;
        setKbLoading(false);
      }
    }
  };

  const applyThresholdPreset = async (mode) => {
    if (settingsBusy) return;
    if (settingsBusyRef.current) return;
    if (settingsSaveAbortRef.current) {
      settingsSaveAbortRef.current.abort();
    }
    const controller = new AbortController();
    settingsSaveAbortRef.current = controller;
    settingsBusyRef.current = true;
    setSettingsBusy(true);
    setSettingsMsg({ text: "", isError: false });
    const body =
      mode === "conservative"
        ? { ref_window: 12, z_threshold: 6.5, l2_threshold: 3.5, top3_threshold: 3.8 }
        : { ref_window: 12, z_threshold: 5.5, l2_threshold: 3.0, top3_threshold: 3.2 };
    try {
      const r = await fetch("/fdc-proxy/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: controller.signal,
      });
      if (settingsSaveAbortRef.current !== controller) return;
      if (r.ok) {
        const nextSettings = await r.json();
        if (settingsSaveAbortRef.current !== controller) return;
        setFdcSettings(nextSettings);
        setSettingsMsg({
          text:
            mode === "conservative"
              ? "已切换为「保守低误报」阈值档位，已同步刷新告警列表与审计指标。"
              : "已切换为「标准均衡」阈值档位，已同步刷新告警列表与审计指标。",
          isError: false,
        });
        loadAlarms();
        loadKbAndSettings();
        if (
          !streamingRef.current &&
          !analysisResultRef.current &&
          selectedWaferRef.current &&
          selectedWaferRef.current !== uploadedWaferRef.current?.wafer_id
        ) {
          setWaferReloadTick((t) => t + 1);
        }
      } else {
        setSettingsMsg({ text: `阈值保存失败：${await readHttpError(r)}`, isError: true });
      }
    } catch (e) {
      if (e.name !== "AbortError" && settingsSaveAbortRef.current === controller) {
        setSettingsMsg({ text: `阈值保存异常：${e.message}`, isError: true });
      }
    } finally {
      if (settingsSaveAbortRef.current === controller) {
        settingsSaveAbortRef.current = null;
        settingsBusyRef.current = false;
        setSettingsBusy(false);
      }
    }
  };

  const filteredFdcCases = (fdcCaseTab === "active" ? fdcCases : fdcRevokedCases).filter((c) => {
    if (!fdcCaseFilter.trim()) return true;
    const kw = fdcCaseFilter.trim().toLowerCase();
    return (
      String(c.chunk_id || "").toLowerCase().includes(kw) ||
      String(c.title || "").toLowerCase().includes(kw) ||
      String(c.subsystem || "").toLowerCase().includes(kw) ||
      String(c.text || c.body || "").toLowerCase().includes(kw)
    );
  });
  const displayedFdcCases = showAllFdcCases ? filteredFdcCases : filteredFdcCases.slice(0, 12);

  const det = detail?.detection || {};
  const mv = detail?.multivariate || {};
  const mod = detail?.modality_breakdown || {};
  const mm = detail?.multimodal || {};
  const causal = detail?.causal_analysis || {};
  const plotEntries = Object.entries(detail?.plot_series || {});
  const analysisId = analysisResult?.id || analysisResult?.analysis_id;
  const diag = analysisResult?.diagnosis || analysisResult?.report || analysisResult;
  const hasStructuredDiag = hasStructuredDiagnosisContent(diag);
  const recommendedActions = resolveRecommendedActions(diag);
  const activePresetMode = resolveFdcPresetMode(fdcSettings);
  const svidPct = clampPercent(mod.machine_pct, 0);
  const rfmPct = clampPercent(mod.rfm_pct, 0);
  const oesPct = clampPercent(mod.oes_pct, 0);
  const activeErrors = getActiveFdcErrorEntries(errors);

  return (
    <div className="flex-1 flex flex-col">
      <div className="border-b border-slate-200 dark:border-slate-800/80 bg-white dark:bg-slate-900/60 px-3 sm:px-5 py-2 flex flex-wrap items-center justify-between gap-2">
        <div role="tablist" aria-label="FDC 功能视图切换" className="flex flex-wrap items-center gap-1.5">
          <button
            ref={(el) => {
              fdcTabRefs.current[0] = el;
            }}
            id="fdc-tab-diagnose"
            type="button"
            role="tab"
            aria-selected={subTab === "diagnose"}
            aria-controls="fdc-panel-diagnose"
            tabIndex={subTab === "diagnose" ? 0 : -1}
            onClick={() => setSubTab("diagnose")}
            onKeyDown={(e) => {
              const nextIdx = resolveNextTabIndex(e.key, 0, 2);
              if (nextIdx === null) return;
              e.preventDefault();
              const nextTab = nextIdx === 0 ? "diagnose" : "kb_settings";
              setSubTab(nextTab);
              if (nextTab === "kb_settings") loadKbAndSettings();
              fdcTabRefs.current[nextIdx]?.focus();
            }}
            className={`px-3 py-1 rounded-lg text-xs font-semibold transition ${
              subTab === "diagnose"
                ? "bg-indigo-600 text-white"
                : "text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
            }`}
          >
            🔍 单片诊断工作台
          </button>
          <button
            ref={(el) => {
              fdcTabRefs.current[1] = el;
            }}
            id="fdc-tab-kb-settings"
            type="button"
            role="tab"
            aria-selected={subTab === "kb_settings"}
            aria-controls="fdc-panel-kb-settings"
            tabIndex={subTab === "kb_settings" ? 0 : -1}
            onClick={() => {
              setSubTab("kb_settings");
              loadKbAndSettings();
            }}
            onKeyDown={(e) => {
              const nextIdx = resolveNextTabIndex(e.key, 1, 2);
              if (nextIdx === null) return;
              e.preventDefault();
              const nextTab = nextIdx === 0 ? "diagnose" : "kb_settings";
              setSubTab(nextTab);
              if (nextTab === "kb_settings") loadKbAndSettings();
              fdcTabRefs.current[nextIdx]?.focus();
            }}
            className={`px-3 py-1 rounded-lg text-xs font-semibold transition ${
              subTab === "kb_settings"
                ? "bg-indigo-600 text-white"
                : "text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
            }`}
          >
            📚 知识库 · 案例 · 阈值配置 ({fdcCases.length})
          </button>
        </div>

        {subTab === "diagnose" && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold text-slate-600 dark:text-slate-300 flex items-center gap-1">
              <Zap className="w-3.5 h-3.5 text-amber-500" />
              一键演示：
            </span>
            {FDC_PRESETS.map((p) => (
              <button
                type="button"
                key={p.waferId}
                onClick={() => handlePreset(p)}
                disabled={streaming}
                className={`px-2.5 py-1 rounded-full border text-xs font-medium disabled:opacity-50 disabled:cursor-not-allowed ${p.cls}`}
              >
                {p.label}
              </button>
            ))}
          </div>
        )}
      </div>

      <div
        id="fdc-panel-kb-settings"
        role="tabpanel"
        aria-labelledby="fdc-tab-kb-settings"
        hidden={subTab !== "kb_settings"}
        className={
          subTab === "kb_settings"
            ? "p-3 sm:p-5 max-w-[1500px] w-full mx-auto grid grid-cols-1 lg:grid-cols-12 gap-4 sm:gap-5"
            : "hidden"
        }
      >
          {kbSettingsError && (
            <div
              role="alert"
              aria-live="assertive"
              className="lg:col-span-12 p-3 rounded-xl bg-red-50 dark:bg-red-950/50 border border-red-300 dark:border-red-500/40 text-xs text-red-700 dark:text-red-200 flex items-center justify-between gap-2"
            >
              <span className="flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                {kbSettingsError}
              </span>
              <button
                type="button"
                onClick={loadKbAndSettings}
                disabled={kbSettingsLoading}
                className="px-2.5 py-1 rounded-lg bg-white dark:bg-slate-900 border border-red-300 dark:border-red-500/40 text-red-700 dark:text-red-200 text-[11px] font-medium hover:bg-red-100 dark:hover:bg-red-900/40 shrink-0 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                重试
              </button>
            </div>
          )}
          <section className="lg:col-span-7 space-y-4">
            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-bold text-slate-800 dark:text-slate-100 flex items-center gap-1.5">
                  <Search className="w-4 h-4 text-indigo-500" />
                  混合 RAG 维修手册检索（BM25 + 向量 RRF）
                </h3>
                <div className="flex flex-wrap items-center gap-1">
                  {FDC_KB_QUICK_TAGS.map((tag) => (
                    <button
                      type="button"
                      key={tag}
                      disabled={kbLoading}
                      onClick={() => {
                        setKbQuery(tag);
                        handleKbSearch(tag);
                      }}
                      className="px-2 py-0.5 rounded-full bg-slate-100 hover:bg-indigo-100 dark:bg-slate-800 dark:hover:bg-indigo-500/20 text-[10px] text-slate-600 dark:text-slate-300 disabled:opacity-50 disabled:cursor-not-allowed"
                    >
                      {tag}
                    </button>
                  ))}
                </div>
              </div>
              <div className="flex gap-2">
                <input
                  id="fdc-kb-search"
                  name="fdc-kb-search"
                  aria-label="检索 FDC 维修手册与案例"
                  value={kbQuery}
                  onChange={(e) => setKbQuery(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.nativeEvent?.isComposing && !kbLoading) {
                      e.preventDefault();
                      handleKbSearch();
                    }
                  }}
                  placeholder="输入故障现象或传感器名（如 Pressure Vat Valve RF Match）"
                  className="flex-1 min-w-0 bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-1.5 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-500 dark:placeholder:text-slate-400 focus:outline-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                />
                <button
                  type="button"
                  onClick={() => handleKbSearch()}
                  disabled={kbLoading || !kbQuery.trim()}
                  className="px-3.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-semibold shrink-0"
                >
                  {kbLoading ? "检索中..." : "检索"}
                </button>
              </div>
              {kbError && (
                <div
                  role="alert"
                  aria-live="assertive"
                  className="p-2.5 rounded-lg bg-red-50 dark:bg-red-950/40 border border-red-300 dark:border-red-500/40 text-xs text-red-700 dark:text-red-200"
                >
                  {kbError}
                </div>
              )}
              {kbSearched && !kbLoading && !kbError && kbHits.length === 0 && (
                <div className="p-3 rounded-lg border border-dashed border-slate-300 dark:border-slate-700 text-xs text-slate-600 dark:text-slate-400 text-center">
                  未检索到与「{kbQuery.trim() || "当前条件"}」相关的维修手册或历史案例。
                </div>
              )}
              {kbHits.length > 0 && (
                <div className="space-y-2 max-h-[280px] overflow-y-auto pr-1">
                  {kbHits.map((h, i) => (
                    <div key={i} className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 text-xs">
                      <div className="flex justify-between font-mono text-[11px] text-indigo-600 dark:text-indigo-300">
                        <span>{h.title || h.chunk_id || h.doc_id || `DOC-${i + 1}`}</span>
                        <span className="shrink-0 ml-2">{h.chunk_id || h.doc_id || ""}</span>
                      </div>
                      <p className="text-slate-700 dark:text-slate-300 mt-1 leading-relaxed line-clamp-3 whitespace-pre-wrap">
                        {cleanMdText(h.content || h.text || h.snippet || "")}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-bold text-slate-800 dark:text-slate-100 flex items-center gap-1.5">
                  <BookOpen className="w-4 h-4 text-emerald-500" />
                  FDC Case Memory 案例库治理（热摘除 · 归档可恢复）
                </h3>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    aria-pressed={fdcCaseTab === "active"}
                    onClick={() => {
                      setFdcCaseTab("active");
                      setShowAllFdcCases(false);
                    }}
                    className={`px-2.5 py-0.5 rounded-lg text-[11px] font-semibold transition ${
                      fdcCaseTab === "active"
                        ? "bg-emerald-600 text-white"
                        : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700"
                    }`}
                  >
                    生效中 ({fdcCases.length})
                  </button>
                  <button
                    type="button"
                    aria-pressed={fdcCaseTab === "revoked"}
                    onClick={() => {
                      setFdcCaseTab("revoked");
                      setShowAllFdcCases(false);
                    }}
                    className={`px-2.5 py-0.5 rounded-lg text-[11px] font-semibold transition ${
                      fdcCaseTab === "revoked"
                        ? "bg-slate-700 text-white dark:bg-slate-600"
                        : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700"
                    }`}
                  >
                    已作废 ({fdcRevokedCases.length})
                  </button>
                  <button
                    type="button"
                    onClick={loadKbAndSettings}
                    disabled={kbSettingsLoading}
                    className="px-2 py-0.5 rounded-lg border border-slate-300 dark:border-slate-700 text-[11px] text-slate-600 dark:text-slate-300 flex items-center gap-1 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    <RefreshCw className={`w-3 h-3 ${kbSettingsLoading ? "animate-spin" : ""}`} />
                    {kbSettingsLoading ? "刷新中..." : "刷新"}
                  </button>
                </div>
              </div>

              <input
                id="fdc-case-filter"
                name="fdc-case-filter"
                aria-label="筛选 FDC 案例"
                value={fdcCaseFilter}
                onChange={(e) => setFdcCaseFilter(e.target.value)}
                placeholder="按案例号 / 晶圆号 / 子系统筛选..."
                className="w-full bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-1.5 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-500 dark:placeholder:text-slate-400 focus:outline-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              />

              {fdcCaseMsg.text && (
                <div
                  role={fdcCaseMsg.isError ? "alert" : "status"}
                  aria-live={fdcCaseMsg.isError ? "assertive" : "polite"}
                  className={`p-2 rounded-lg border text-xs ${
                    fdcCaseMsg.isError
                      ? "bg-red-50 dark:bg-red-950/40 border-red-300 dark:border-red-500/40 text-red-700 dark:text-red-200"
                      : "bg-indigo-50 dark:bg-indigo-950/40 border-indigo-200 dark:border-indigo-500/30 text-indigo-800 dark:text-indigo-200"
                  }`}
                >
                  {fdcCaseMsg.text}
                </div>
              )}

              {!fdcCasesConnected && fdcCasesError && (
                <div
                  role="alert"
                  aria-live="polite"
                  className="p-2 rounded-lg border bg-amber-50 dark:bg-amber-950/40 border-amber-300 dark:border-amber-500/40 text-amber-800 dark:text-amber-200 text-xs flex items-center gap-1.5"
                >
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                  <span>FDC 服务断联：{fdcCasesError}（本地已作废归档仍可查看）</span>
                </div>
              )}

              {filteredFdcCases.length === 0 ? (
                <div className="p-6 text-center text-xs text-slate-600 dark:text-slate-400 border border-dashed border-slate-300 dark:border-slate-700 rounded-lg">
                  {fdcCaseFilter.trim()
                    ? `没有匹配「${fdcCaseFilter.trim()}」的案例，请清空筛选词查看全部。`
                    : fdcCaseTab === "active"
                    ? !fdcCasesConnected
                      ? "FDC 服务当前断联，暂无法读取生效中案例，请确认 FDC 服务在线后点击刷新。"
                      : "暂无生效中的沉淀案例，可在单片诊断复核后点击「📌 沉淀案例」。"
                    : "暂无已作废的 FDC 案例。"}
                </div>
              ) : (
                <div className="space-y-2.5">
                  {displayedFdcCases.map((c) => {
                    const cid = c.chunk_id;
                    const bodyText = c.text || c.body || c.summary || c.content || c.snippet || "";
                    const isExpanded = expandedFdcCase === cid;
                    const isRevoked = fdcCaseTab === "revoked";
                    return (
                      <div
                        key={cid}
                        className={`p-3 rounded-lg border text-xs ${
                          isRevoked
                            ? "bg-slate-100/70 dark:bg-slate-950/60 border-slate-300 dark:border-slate-800 opacity-85"
                            : "bg-slate-50 dark:bg-slate-950 border-slate-200 dark:border-slate-800"
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-1.5 font-semibold text-slate-800 dark:text-slate-200">
                            <span>{c.title || cid}</span>
                            <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-800 dark:bg-indigo-500/20 dark:text-indigo-300">
                              {cid}
                            </span>
                            {c.subsystem && (
                              <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-800 text-slate-700 dark:text-slate-300">
                                {SUBSYSTEM_ZH[c.subsystem] || c.subsystem}
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              aria-expanded={isExpanded}
                              onClick={() => setExpandedFdcCase(isExpanded ? null : cid)}
                              className="px-2 py-0.5 rounded border border-slate-300 dark:border-slate-700 text-[11px] text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 flex items-center gap-0.5"
                            >
                              {isExpanded ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
                              {isExpanded ? "收起" : "全文"}
                            </button>
                            {!isRevoked ? (
                              <button
                                ref={(el) => {
                                  if (el) fdcRevokeTriggerRefs.current[cid] = el;
                                  else delete fdcRevokeTriggerRefs.current[cid];
                                }}
                                type="button"
                                aria-expanded={fdcRevokeTarget === cid}
                                aria-controls={`fdc-revoke-panel-${cid}`}
                                onClick={() => {
                                  if (fdcRevokeTarget === cid) {
                                    closeFdcRevokePopover(cid, false);
                                  } else {
                                    setFdcRevokeTarget(cid);
                                    setFdcRevokeReason("误操作沉淀或结论已过时");
                                  }
                                }}
                                disabled={fdcCaseBusy}
                                className="px-2 py-0.5 rounded border border-red-300 dark:border-red-500/40 bg-red-50 dark:bg-red-950/30 text-red-700 dark:text-red-300 text-[11px] font-medium flex items-center gap-1 hover:bg-red-100 dark:hover:bg-red-900/40 disabled:opacity-50 disabled:cursor-not-allowed"
                              >
                                <Ban className="w-3 h-3" />
                                作废下线
                              </button>
                            ) : (
                              <button
                                type="button"
                                onClick={() => handleFdcRestore(cid)}
                                disabled={fdcCaseBusy}
                                className="px-2 py-0.5 rounded border border-emerald-300 dark:border-emerald-500/40 bg-emerald-50 dark:bg-emerald-950/30 text-emerald-700 dark:text-emerald-300 text-[11px] font-medium flex items-center gap-1 hover:bg-emerald-100 dark:hover:bg-emerald-900/40 disabled:opacity-50 disabled:cursor-not-allowed"
                              >
                                <ArchiveRestore className="w-3 h-3" />
                                恢复生效
                              </button>
                            )}
                          </div>
                        </div>
                        <p className={`mt-1.5 whitespace-pre-wrap leading-relaxed ${isRevoked ? "line-through text-slate-600 dark:text-slate-400" : "text-slate-600 dark:text-slate-400"} ${isExpanded ? "" : "line-clamp-3"}`}>
                          {cleanMdText(bodyText) || "（该案例无正文内容）"}
                        </p>
                        {isRevoked && c.revoked_reason && (
                          <div className="mt-1.5 text-[11px] text-red-700 dark:text-red-300 flex items-center gap-1">
                            <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                            作废原因：{c.revoked_reason}（{String(c.revoked_at || "").slice(0, 16).replace("T", " ")}）
                          </div>
                        )}
                        {fdcRevokeTarget === cid && !isRevoked && (
                          <div
                            id={`fdc-revoke-panel-${cid}`}
                            role="region"
                            aria-label={`作废 FDC 案例 ${cid} 确认`}
                            onKeyDown={(e) => {
                              if (e.key === "Escape" && !e.nativeEvent?.isComposing) {
                                e.preventDefault();
                                e.stopPropagation();
                                closeFdcRevokePopover(cid, true);
                              }
                            }}
                            className="mt-2 pt-2 border-t border-red-200 dark:border-red-900/50 flex flex-wrap items-center gap-2"
                          >
                            <input
                              ref={fdcRevokeInputRef}
                              id={`fdc-revoke-reason-${cid}`}
                              name={`fdc-revoke-reason-${cid}`}
                              aria-label="FDC 案例作废原因"
                              value={fdcRevokeReason}
                              onChange={(e) => setFdcRevokeReason(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === "Enter" && !e.nativeEvent?.isComposing && !fdcCaseBusy) {
                                  e.preventDefault();
                                  handleFdcRevoke(cid);
                                }
                              }}
                              placeholder="输入作废原因（将保留归档快照并从索引摘除 · Esc 取消）"
                              className="flex-1 min-w-0 w-full sm:w-auto sm:min-w-[200px] bg-white dark:bg-slate-900 border border-red-300 dark:border-red-700 rounded px-2.5 py-1 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-500 dark:placeholder:text-slate-400 focus:outline-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                            />
                            <button
                              type="button"
                              onClick={() => handleFdcRevoke(cid)}
                              disabled={fdcCaseBusy}
                              className="px-3 py-1 rounded bg-red-600 hover:bg-red-500 text-white text-xs font-semibold disabled:opacity-50 disabled:cursor-not-allowed"
                            >
                              确认作废
                            </button>
                            <button
                              type="button"
                              onClick={() => closeFdcRevokePopover(cid, true)}
                              className="px-2 py-1 rounded text-xs text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-800"
                            >
                              取消
                            </button>
                          </div>
                        )}
                      </div>
                    );
                  })}
                  {filteredFdcCases.length > 12 && (
                    <div className="pt-1 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600 dark:text-slate-400">
                      <span>
                        {showAllFdcCases
                          ? `已展示全部 ${filteredFdcCases.length} 条案例`
                          : `当前展示前 12 条（共 ${filteredFdcCases.length} 条，其余 ${filteredFdcCases.length - 12} 条已折叠）`}
                      </span>
                      <button
                        type="button"
                        onClick={() => setShowAllFdcCases((prev) => !prev)}
                        className="px-2.5 py-1 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 text-indigo-600 dark:text-indigo-300 font-medium"
                      >
                        {showAllFdcCases ? "收起至前 12 条" : `展开全部 (${filteredFdcCases.length})`}
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>

          <section className="lg:col-span-5 space-y-4">
            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-bold text-slate-800 dark:text-slate-100 flex items-center gap-1.5">
                  <Settings className="w-4 h-4 text-amber-500" />
                  FDC 检测阈值配置（LAM 9600）
                </h3>
                <span
                  className={`px-1.5 py-0.5 rounded text-[10px] font-medium ${
                    fdcSettings
                      ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-300"
                      : "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300"
                  }`}
                >
                  {kbSettingsLoading ? "同步中..." : fdcSettings ? "已同步 FDC" : "未加载"}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-2 text-xs font-mono text-slate-700 dark:text-slate-200">
                <div className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                  Z 阈值: <span className="font-bold">{fdcSettings?.z_threshold != null ? `${fdcSettings.z_threshold}σ` : "--"}</span>
                </div>
                <div className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                  滑窗基线: <span className="font-bold">{fdcSettings?.ref_window != null ? `${fdcSettings.ref_window} 片` : "--"}</span>
                </div>
                <div className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                  RMS L2: <span className="font-bold">{fdcSettings?.l2_threshold ?? "--"}</span>
                </div>
                <div className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                  Top3 RMS: <span className="font-bold">{fdcSettings?.top3_threshold ?? "--"}</span>
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  aria-pressed={activePresetMode === "conservative"}
                  disabled={settingsBusy}
                  onClick={() => applyThresholdPreset("conservative")}
                  className={`px-3 py-1.5 rounded-lg disabled:opacity-50 disabled:cursor-not-allowed text-xs transition ${
                    activePresetMode === "conservative"
                      ? "bg-indigo-600 hover:bg-indigo-500 text-white font-semibold"
                      : "bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 font-medium"
                  }`}
                >
                  保守低误报 (6.5σ)
                </button>
                <button
                  type="button"
                  aria-pressed={activePresetMode === "balanced"}
                  disabled={settingsBusy}
                  onClick={() => applyThresholdPreset("balanced")}
                  className={`px-3 py-1.5 rounded-lg disabled:opacity-50 disabled:cursor-not-allowed text-xs transition ${
                    activePresetMode === "balanced"
                      ? "bg-indigo-600 hover:bg-indigo-500 text-white font-semibold"
                      : "bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 font-medium"
                  }`}
                >
                  标准均衡 (5.5σ)
                </button>
              </div>
              {settingsMsg.text && (
                <div
                  role={settingsMsg.isError ? "alert" : "status"}
                  aria-live={settingsMsg.isError ? "assertive" : "polite"}
                  className={`text-xs ${settingsMsg.isError ? "text-red-600 dark:text-red-400" : "text-emerald-600 dark:text-emerald-400"}`}
                >
                  {settingsMsg.text}
                </div>
              )}
            </div>

            {auditSummary && (
              <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-3">
                <h3 className="text-xs font-bold text-slate-800 dark:text-slate-100">
                  FDC 129 片跨批次检测与审计指标
                </h3>
                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="p-2.5 rounded-lg bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-500/30">
                    <div className="text-[11px] text-slate-600 dark:text-slate-400">故障检出率</div>
                    <div className="text-base font-bold text-emerald-700 dark:text-emerald-300 mt-0.5">
                      {auditSummary.fault_detections || "18/21"}
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-sky-50 dark:bg-sky-950/30 border border-sky-200 dark:border-sky-500/30">
                    <div className="text-[11px] text-slate-600 dark:text-slate-400">子系统定位准确</div>
                    <div className="text-base font-bold text-sky-700 dark:text-sky-300 mt-0.5">
                      {auditSummary.detected_subsystem_localization || "18/18"}
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                    <div className="text-[11px] text-slate-600 dark:text-slate-400">滑窗正常误报</div>
                    <div className="text-base font-bold text-slate-900 dark:text-slate-100 mt-0.5">
                      {auditSummary.moving_ref_normal_false_positives || "8/108"}
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                    <div className="text-[11px] text-slate-600 dark:text-slate-400">算法版本</div>
                    <div className="text-xs font-mono font-bold text-indigo-600 dark:text-indigo-300 mt-1 truncate">
                      {auditSummary.method_version || "lam9600-v2"}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </section>
      </div>

      <div
        id="fdc-panel-diagnose"
        role="tabpanel"
        aria-labelledby="fdc-tab-diagnose"
        hidden={subTab !== "diagnose"}
        className={subTab === "diagnose" ? "flex-1 flex flex-col" : "hidden"}
      >
          <div className="border-b border-slate-200 dark:border-slate-800/80 bg-slate-100/70 dark:bg-slate-900/40 px-3 sm:px-5 py-2 flex flex-wrap items-center gap-2.5 sm:gap-3">
            <div className="flex items-center gap-2 min-w-0 max-w-full">
              <label htmlFor="fdc-wafer-select" className="text-xs font-medium text-slate-600 dark:text-slate-400 shrink-0">
                告警晶圆
              </label>
              <select
                id="fdc-wafer-select"
                name="fdc-wafer-select"
                value={selectedWafer}
                onChange={(e) => setSelectedWafer(e.target.value)}
                className="min-w-0 max-w-full bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-lg px-2.5 py-1 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus-visible:ring-indigo-500"
              >
                {uploadedWafer && !alarms.some((a) => a.wafer_id === uploadedWafer.wafer_id) && (
                  <option value={uploadedWafer.wafer_id}>
                    [已上传] {uploadedWafer.filename} ({uploadedWafer.wafer_id})
                  </option>
                )}
                {selectedWafer &&
                  selectedWafer !== uploadedWafer?.wafer_id &&
                  !alarms.some((a) => a.wafer_id === selectedWafer) && (
                    <option value={selectedWafer}>{selectedWafer}（当前晶圆）</option>
                  )}
                {alarms.map((a) => (
                  <option key={a.wafer_id} value={a.wafer_id}>
                    {a.wafer_id} ({a.experiment}) · 健康度 {a.health_index} · {a.top_variable} [{SUBSYSTEM_ZH[a.subsystem] || a.subsystem}]
                  </option>
                ))}
              </select>
            </div>

            {streaming ? (
              <button
                type="button"
                onClick={cancelStreaming}
                className="px-3.5 py-1 rounded-lg bg-red-600 hover:bg-red-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm"
              >
                <Square className="w-3 h-3" />
                中止推理
              </button>
            ) : (
              <button
                type="button"
                onClick={() => runSseAnalysis()}
                disabled={!selectedWafer}
                className="px-3.5 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm"
              >
                <Play className="w-3.5 h-3.5" />
                开始 FDC Agent 排障
              </button>
            )}

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={streaming}
              className="px-3 py-1 rounded-lg bg-white dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 disabled:opacity-50 disabled:cursor-not-allowed border border-slate-300 dark:border-slate-700 text-xs text-slate-700 dark:text-slate-200 flex items-center gap-1.5"
            >
              <Upload className="w-3.5 h-3.5" />
              上传晶圆 CSV
            </button>
            <input ref={fileInputRef} type="file" accept=".csv" onChange={handleUploadCsv} className="hidden" />

            <button
              type="button"
              onClick={loadAlarms}
              disabled={loading}
              className="px-2.5 py-1 rounded-lg bg-white dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 disabled:opacity-50 disabled:cursor-not-allowed border border-slate-300 dark:border-slate-700 text-xs text-slate-700 dark:text-slate-200 flex items-center gap-1"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
              刷新
            </button>
          </div>

          {activeErrors.length > 0 && (
            <div className="mx-3 sm:mx-5 mt-4 space-y-2">
              {activeErrors.map(({ scope, message }) => (
                <div
                  key={scope}
                  role="alert"
                  aria-live="assertive"
                  data-error-scope={scope}
                  className="p-3 rounded-xl bg-red-50 dark:bg-red-950/50 border border-red-300 dark:border-red-500/40 text-xs text-red-700 dark:text-red-200 flex flex-wrap items-center justify-between gap-2"
                >
                  <span className="flex items-center gap-2">
                    <AlertTriangle className="w-4 h-4 shrink-0" />
                    {message}
                  </span>
                  <div className="flex items-center gap-1.5 shrink-0">
                    {scope === "detail" && !detail && selectedWafer && (
                      <button
                        type="button"
                        disabled={detailLoading}
                        onClick={() => setWaferReloadTick((t) => t + 1)}
                        className="px-2.5 py-1 rounded-lg bg-white dark:bg-slate-900 border border-red-300 dark:border-red-500/40 text-red-700 dark:text-red-200 text-[11px] font-medium hover:bg-red-100 dark:hover:bg-red-900/40 shrink-0 disabled:opacity-50 disabled:cursor-not-allowed"
                      >
                        {detailLoading ? "加载中..." : "重试加载"}
                      </button>
                    )}
                    {scope === "alarms" && (
                      <button
                        type="button"
                        disabled={loading}
                        onClick={loadAlarms}
                        className="px-2.5 py-1 rounded-lg bg-white dark:bg-slate-900 border border-red-300 dark:border-red-500/40 text-red-700 dark:text-red-200 text-[11px] font-medium hover:bg-red-100 dark:hover:bg-red-900/40 shrink-0 disabled:opacity-50 disabled:cursor-not-allowed"
                      >
                        {loading ? "重试中..." : "重试连接"}
                      </button>
                    )}
                    <button
                      type="button"
                      aria-label="关闭此错误提示"
                      onClick={() => setScopedErr(scope, "")}
                      className="px-2 py-1 rounded-lg text-[11px] text-red-700 dark:text-red-200 hover:bg-red-100 dark:hover:bg-red-900/40"
                    >
                      关闭
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-4 sm:gap-5 p-3 sm:p-5 max-w-[1600px] w-full mx-auto">
            <section className="lg:col-span-6 flex flex-col gap-4">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-3 shadow-sm">
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">健康指数</div>
                  <div className="text-xl font-bold text-red-600 dark:text-red-400 mt-0.5">
                    {formatFiniteNumber(det.health_index, 1)}
                  </div>
                </div>
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-3 shadow-sm">
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">最大 |Z|</div>
                  <div className="text-xl font-bold text-amber-600 dark:text-amber-400 mt-0.5">
                    {formatZScore(det.max_abs_z, 2)}
                  </div>
                </div>
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-3 shadow-sm">
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">PCA T²</div>
                  <div className="text-xl font-bold text-sky-600 dark:text-sky-400 mt-0.5">
                    {formatFiniteNumber(mv.t2, 1)}
                  </div>
                </div>
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-3 shadow-sm">
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">PCA SPE</div>
                  <div className="text-xl font-bold text-purple-600 dark:text-purple-400 mt-0.5">
                    {formatFiniteNumber(mv.spe, 1)}
                  </div>
                </div>
              </div>

              {mod.machine_pct != null && (
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-3 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-slate-800 dark:text-slate-100">三模态融合监测（SVID · RFM · OES）</span>
                      {mm.co_elevated && (
                        <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-amber-100 text-amber-800 border border-amber-300 dark:bg-amber-500/20 dark:text-amber-300 dark:border-amber-500/40">
                          ⚡ 多模态同步抬升
                        </span>
                      )}
                    </div>
                    <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
                      <span className="text-sky-600 dark:text-sky-400">
                        SVID {svidPct}%
                        {toFiniteNumber(mod.machine_z) !== null ? ` (${formatZScore(mod.machine_z, 1)})` : ""}
                      </span>
                      <span className="text-purple-600 dark:text-purple-400">
                        RFM {rfmPct}%
                        {toFiniteNumber(mod.rfm_z) !== null ? ` (${formatZScore(mod.rfm_z, 1)})` : ""}
                      </span>
                      <span className="text-emerald-600 dark:text-emerald-400">
                        OES {oesPct}%
                        {toFiniteNumber(mod.oes_z) !== null ? ` (${formatZScore(mod.oes_z, 1)})` : ""}
                      </span>
                    </div>
                  </div>
                  <div
                    role="img"
                    aria-label={`三模态贡献占比：SVID ${svidPct}%，RFM ${rfmPct}%，OES ${oesPct}%`}
                    className="w-full h-2 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden flex"
                  >
                    <div className="bg-sky-500 h-full" style={{ width: `${svidPct}%` }} />
                    <div className="bg-purple-500 h-full" style={{ width: `${rfmPct}%` }} />
                    <div className="bg-emerald-500 h-full" style={{ width: `${oesPct}%` }} />
                  </div>

                  {mm.rfm || mm.oes ? (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 pt-1">
                      {/* RFM Modality Card */}
                      <div className="rounded-lg border border-purple-200/80 dark:border-purple-500/30 bg-purple-50/40 dark:bg-purple-950/20 p-2.5 space-y-2">
                        <div className="flex items-center justify-between gap-1.5">
                          <span className="font-semibold text-[11px] text-purple-900 dark:text-purple-200 flex items-center gap-1">
                            <Zap className="w-3.5 h-3.5 text-purple-500" />
                            RFM 射频谐波
                          </span>
                          {mm.rfm ? (
                            <span
                              className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                                mm.rfm.is_anomaly
                                  ? "bg-red-100 text-red-700 dark:bg-red-500/20 dark:text-red-300"
                                  : "bg-emerald-100 text-emerald-700 dark:bg-emerald-500/20 dark:text-emerald-300"
                              }`}
                            >
                              {mm.rfm.is_anomaly ? "超限异常" : "正常"} · {formatZScore(mm.rfm.top5_rms_z, 2)}
                            </span>
                          ) : (
                            <span className="text-[10px] text-slate-600 dark:text-slate-400">无数据</span>
                          )}
                        </div>
                        {mm.rfm ? (
                          <>
                            <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] text-slate-600 dark:text-slate-400">
                              <span>阈值 2.8σ · 瞬态峰值 {formatZScore(mm.rfm.temporal?.temporal_peak_z, 1)}</span>
                              {mm.rfm.temporal?.transient_flag && (
                                <span className="px-1.5 py-0.5 rounded bg-red-100 text-red-700 dark:bg-red-500/20 dark:text-red-300 font-semibold">
                                  瞬态打火/尖峰
                                </span>
                              )}
                            </div>
                            <div className="space-y-1">
                              {(mm.rfm.top_channels || []).slice(0, 3).map((ch, idx) => {
                                const zNum = toFiniteNumber(ch?.z_score, null);
                                const absZ = zNum === null ? 0 : Math.abs(zNum);
                                const pct = computeZBarPercent(zNum, 6, 6);
                                return (
                                  <div key={idx} className="space-y-0.5">
                                    <div className="flex items-center justify-between text-[11px] font-mono">
                                      <span className="text-slate-700 dark:text-slate-200 truncate max-w-[70%]" title={ch.channel}>
                                        {ch.channel}
                                      </span>
                                      <span className={absZ >= 2.8 ? "text-red-600 dark:text-red-400 font-semibold" : "text-slate-600 dark:text-slate-400"}>
                                        {formatZScore(ch?.z_score, 2)}
                                      </span>
                                    </div>
                                    <div className="w-full h-1 rounded-full bg-purple-200/60 dark:bg-purple-900/40 overflow-hidden">
                                      <div
                                        className={`h-full rounded-full ${absZ >= 2.8 ? "bg-red-500" : "bg-purple-500"}`}
                                        style={{ width: `${pct}%` }}
                                      />
                                    </div>
                                  </div>
                                );
                              })}
                            </div>
                          </>
                        ) : (
                          <div className="text-[11px] text-slate-600 dark:text-slate-400 py-2">该片晶圆未匹配到 RFM 谐波记录</div>
                        )}
                      </div>

                      {/* OES Modality Card */}
                      <div className="rounded-lg border border-emerald-200/80 dark:border-emerald-500/30 bg-emerald-50/40 dark:bg-emerald-950/20 p-2.5 space-y-2">
                        <div className="flex items-center justify-between gap-1.5">
                          <span className="font-semibold text-[11px] text-emerald-900 dark:text-emerald-200 flex items-center gap-1">
                            <Sparkles className="w-3.5 h-3.5 text-emerald-500" />
                            OES 等离子光谱
                          </span>
                          {mm.oes ? (
                            <span
                              className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                                mm.oes.is_anomaly
                                  ? "bg-red-100 text-red-700 dark:bg-red-500/20 dark:text-red-300"
                                  : "bg-emerald-100 text-emerald-700 dark:bg-emerald-500/20 dark:text-emerald-300"
                              }`}
                            >
                              {mm.oes.is_anomaly ? "超限异常" : "正常"} · {formatZScore(mm.oes.top5_rms_z, 2)}
                            </span>
                          ) : (
                            <span className="text-[10px] text-slate-600 dark:text-slate-400">无数据</span>
                          )}
                        </div>
                        {mm.oes ? (
                          <>
                            <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] text-slate-600 dark:text-slate-400">
                              <span>
                                阈值 3.6σ · 光强斜率 {formatFiniteNumber(mm.oes.temporal?.total_intensity_slope, 1)}
                              </span>
                              {mm.oes.temporal?.transient_flag && (
                                <span className="px-1.5 py-0.5 rounded bg-red-100 text-red-700 dark:bg-red-500/20 dark:text-red-300 font-semibold">
                                  光谱瞬态异常
                                </span>
                              )}
                            </div>
                            <div className="space-y-1.5">
                              {(mm.oes.top_channels || []).slice(0, 3).map((ch, idx) => {
                                const zNum = toFiniteNumber(ch?.z_score, null);
                                const absZ = zNum === null ? 0 : Math.abs(zNum);
                                const pct = computeZBarPercent(zNum, 6, 6);
                                return (
                                  <div key={idx} className="space-y-0.5">
                                    <div className="flex items-center justify-between text-[11px] font-mono">
                                      <span className="text-slate-700 dark:text-slate-200 truncate">
                                        {ch.channel}
                                        {ch.species_hint && (
                                          <span className="ml-1 font-sans text-[10px] text-emerald-700 dark:text-emerald-300">
                                            {ch.species_hint.replace("（参考谱带）", "")}
                                          </span>
                                        )}
                                      </span>
                                      <span className={absZ >= 3.6 ? "text-red-600 dark:text-red-400 font-semibold shrink-0 ml-1" : "text-slate-600 dark:text-slate-400 shrink-0 ml-1"}>
                                        {formatZScore(ch?.z_score, 2)}
                                      </span>
                                    </div>
                                    <div className="w-full h-1 rounded-full bg-emerald-200/60 dark:bg-emerald-900/40 overflow-hidden">
                                      <div
                                        className={`h-full rounded-full ${absZ >= 3.6 ? "bg-red-500" : "bg-emerald-500"}`}
                                        style={{ width: `${pct}%` }}
                                      />
                                    </div>
                                  </div>
                                );
                              })}
                            </div>
                          </>
                        ) : (
                          <div className="text-[11px] text-slate-600 dark:text-slate-400 py-2">该片晶圆未匹配到 OES 光谱记录</div>
                        )}
                      </div>
                    </div>
                  ) : (
                    <div className="text-[11px] text-slate-600 dark:text-slate-400">
                      当前为独立 SVID 传感器数据，未附带同步 RFM 谐波与 OES 光谱记录。
                    </div>
                  )}
                </div>
              )}

              <div>
                <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                  <h3 className="text-xs font-semibold text-slate-700 dark:text-slate-300 flex items-center gap-1.5">
                    <Waves className="w-3.5 h-3.5 text-indigo-500" />
                    SVID 机台状态波形（18 通道 · ±2σ 基线）
                  </h3>
                  <select
                    id="fdc-channel-select"
                    name="fdc-channel-select"
                    aria-label="切换查看任意 18 通道"
                    value={selectedChannelVar}
                    onChange={(e) => inspectChannel(e.target.value)}
                    className="max-w-full bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded px-2 py-0.5 text-[11px] text-slate-800 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus-visible:ring-indigo-500"
                  >
                    <option value="">切换查看任意 18 通道...</option>
                    {(detail?.all_signals || []).map((s) => (
                      <option key={s.variable} value={s.variable}>
                        {s.variable} ({formatZScore(s.z_score, 2)})
                      </option>
                    ))}
                  </select>
                </div>

                {extraChannel?.series && (
                  <div className="mb-3">
                    <WaveformCard
                      name={`${extraChannel.variable} (${SUBSYSTEM_ZH[extraChannel.subsystem] || extraChannel.subsystem} · ${formatZScore(extraChannel.z_score, 2)})`}
                      points={extraChannel.series}
                      isDark={isDark}
                      highlight
                    />
                  </div>
                )}

                {plotEntries.length > 0 ? (
                  <div className={`grid grid-cols-1 ${plotEntries.length === 3 ? "md:grid-cols-1" : "md:grid-cols-2"} gap-3`}>
                    {plotEntries.slice(0, 4).map(([name, pts]) => (
                      <WaveformCard key={name} name={name} points={pts} isDark={isDark} />
                    ))}
                  </div>
                ) : (
                  <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-dashed border-slate-300 dark:border-slate-800 text-center text-xs text-slate-600 dark:text-slate-400">
                    {loading || detailLoading ? "正在加载 FDC 传感器通道波形..." : "暂无可渲染的 SVID 传感器波形，请选择告警晶圆或上传 CSV。"}
                  </div>
                )}
              </div>

              <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-2.5">
                <h3 className="text-xs font-semibold text-slate-800 dark:text-slate-200 flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-amber-500" />
                  物理因果拓扑 & Top 贡献传感器（点击传感器看波形）
                </h3>
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-slate-600 dark:text-slate-400">上游根因：</span>
                  {(causal.likely_upstream_roots || []).length > 0 ? (
                    causal.likely_upstream_roots.map((r) => (
                      <span key={r} className="px-2 py-0.5 rounded-full bg-red-100 text-red-800 border border-red-300 dark:bg-red-500/20 dark:text-red-300 font-semibold">
                        {SUBSYSTEM_ZH[r] || r}
                      </span>
                    ))
                  ) : (
                    <span className="text-[11px] text-slate-600 dark:text-slate-400">当前晶圆无显著上游异常子系统</span>
                  )}
                  {(causal.likely_downstream_symptoms || []).length > 0 && (
                    <>
                      <span className="text-slate-600 dark:text-slate-400 ml-2">下游伴随：</span>
                      {causal.likely_downstream_symptoms.map((s, i) => {
                        const sub = typeof s === "string" ? s : s.subsystem;
                        return (
                          <span key={i} className="px-2 py-0.5 rounded-full bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                            {SUBSYSTEM_ZH[sub] || sub}
                          </span>
                        );
                      })}
                    </>
                  )}
                </div>
                {(detail?.top_contributors || []).length > 0 ? (
                  <div className="flex flex-wrap gap-1.5">
                    {detail.top_contributors.map((c, idx) => {
                      const isSelected = selectedChannelVar === c.variable;
                      return (
                        <button
                          type="button"
                          key={idx}
                          aria-pressed={isSelected}
                          onClick={() => inspectChannel(isSelected ? "" : c.variable)}
                          className={`px-2 py-1 rounded-lg border text-xs font-mono flex items-center gap-1.5 transition ${
                            isSelected
                              ? "bg-indigo-50 dark:bg-indigo-500/20 border-indigo-400 dark:border-indigo-400 ring-1 ring-indigo-500/30"
                              : "bg-slate-50 hover:bg-indigo-50 dark:bg-slate-950 dark:hover:bg-indigo-500/15 border-slate-200 dark:border-slate-800"
                          }`}
                        >
                          <span className="font-bold text-slate-900 dark:text-slate-100">{c.variable}</span>
                          <span className="text-red-600 dark:text-red-400">{formatZScore(c.z_score, 1)}</span>
                          {(c.shape_label || c.shape) && (
                            <span className="text-[10px] text-indigo-600 dark:text-indigo-300 font-sans">
                              {c.shape_label || SHAPE_ZH[c.shape] || c.shape}
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">暂无 Top 贡献传感器列表</div>
                )}
              </div>
            </section>

            <section className="lg:col-span-6 flex flex-col gap-4">
              <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-2.5">
                <div className="flex flex-wrap items-center gap-1.5">
                  {QUESTION_PRESETS.map((qp) => (
                    <button
                      type="button"
                      key={qp.label}
                      onClick={() => setQuestion(qp.text)}
                      className="px-2.5 py-1 rounded-full bg-slate-100 hover:bg-indigo-100 dark:bg-slate-800 dark:hover:bg-indigo-500/20 text-xs font-medium text-slate-700 dark:text-slate-200"
                    >
                      {qp.label}
                    </button>
                  ))}
                </div>
                <div className="flex gap-2">
                  <input
                    id="fdc-question-input"
                    name="fdc-question-input"
                    aria-label="输入 FDC 排障问题"
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.nativeEvent.isComposing && !streaming && selectedWafer) {
                        e.preventDefault();
                        runSseAnalysis();
                      }
                    }}
                    className="flex-1 min-w-0 bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-1.5 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-500 dark:placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus-visible:ring-indigo-500"
                    placeholder="输入想让 FDC Agent 重点排查的问题..."
                  />
                  <button
                    type="button"
                    onClick={() => runSseAnalysis()}
                    disabled={streaming || !selectedWafer}
                    className="px-4 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-semibold shrink-0"
                  >
                    {streaming ? "推理中..." : "发送排查"}
                  </button>
                </div>
              </div>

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

              {analysisResult ? (
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 sm:p-5 shadow-sm space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-bold text-slate-900 dark:text-slate-100">
                        FDC 排障结论（{analysisResult.wafer_id || selectedWafer}）
                      </span>
                      {analysisResult.mode && (
                        <span className="text-[10px] px-2 py-0.5 rounded bg-sky-100 text-sky-800 dark:bg-sky-500/20 dark:text-sky-300 font-medium">
                          {MODE_ZH[analysisResult.mode] || analysisResult.mode}
                        </span>
                      )}
                    </div>
                    {analysisId && (
                      <a
                        href={`/fdc-proxy/api/analyses/${encodeURIComponent(analysisId)}/export?format=md`}
                        target="_blank"
                        rel="noreferrer"
                        className="px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 border border-slate-300 dark:border-slate-700 text-xs text-slate-800 dark:text-slate-200 flex items-center gap-1 font-medium"
                      >
                        <Download className="w-3.5 h-3.5" />
                        导出 .md
                      </a>
                    )}
                  </div>

                  {hasStructuredDiag ? (
                    <div className="space-y-3 text-xs">
                      {Array.isArray(diag.observations) && diag.observations.length > 0 && (
                        <div className="bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded-lg p-3">
                          <div className="font-semibold text-slate-800 dark:text-slate-200 mb-1.5">核心异常观测</div>
                          <ul className="list-disc list-inside space-y-1 text-slate-700 dark:text-slate-300">
                            {diag.observations.map((obs, i) => (
                              <li key={i}>{formatDiagnosisItem(obs)}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {Array.isArray(diag.possible_causes) && diag.possible_causes.length > 0 && (
                        <div className="space-y-2">
                          <div className="font-semibold text-slate-700 dark:text-slate-300">根因假设与证据链</div>
                          {diag.possible_causes.map((c, i) => (
                            <div key={i} className="bg-amber-50/60 dark:bg-amber-950/20 border border-amber-200 dark:border-amber-500/30 rounded-lg p-3">
                              <div className="flex flex-wrap items-start justify-between gap-2">
                                <span className="font-medium text-slate-900 dark:text-slate-100 leading-relaxed">
                                  #{i + 1} {formatDiagnosisItem(c)}
                                </span>
                                <div className="flex flex-wrap gap-1 shrink-0">
                                  {(c.evidence_ids || []).map((eid) => (
                                    <span key={eid} className="px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-800 dark:bg-indigo-500/20 dark:text-indigo-300 font-mono text-[10px]">
                                      {eid}
                                    </span>
                                  ))}
                                </div>
                              </div>
                            </div>
                          ))}
                        </div>
                      )}

                      {Array.isArray(diag.recommended_checks) && diag.recommended_checks.length > 0 && (
                        <div className="bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded-lg p-3 space-y-1.5">
                          <div className="font-semibold text-slate-800 dark:text-slate-200">建议排查与维护步骤</div>
                          {diag.recommended_checks.map((chk, i) => (
                            <div key={i} className="flex flex-wrap items-start justify-between gap-2 text-slate-700 dark:text-slate-300">
                              <span>• {formatDiagnosisItem(chk)}</span>
                              <div className="flex flex-wrap gap-1 shrink-0">
                                {(chk.evidence_ids || []).map((eid) => (
                                  <span key={eid} className="px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-800 text-slate-700 dark:text-slate-300 font-mono text-[10px]">
                                    {eid}
                                  </span>
                                ))}
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="text-xs text-slate-800 dark:text-slate-200 leading-relaxed bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded-lg p-3.5 whitespace-pre-wrap">
                      {formatDiagnosisFallbackSummary(diag)}
                    </div>
                  )}

                  {recommendedActions.length > 0 && (
                    <div className="text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded-lg p-3">
                      <div className="font-semibold text-slate-800 dark:text-slate-200 mb-1">建议排查与维修步骤</div>
                      <ul className="list-disc list-inside space-y-1 text-slate-700 dark:text-slate-300">
                        {recommendedActions.map((a, i) => (
                          <li key={i}>{formatDiagnosisItem(a)}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {analysisId && (
                    <div className="pt-3 border-t border-slate-200 dark:border-slate-800 space-y-2">
                      <div className="text-xs font-semibold text-slate-700 dark:text-slate-300 flex items-center gap-1">
                        <MessageSquare className="w-3.5 h-3.5 text-indigo-500" />
                        继续追问 FDC Agent
                      </div>
                      {followups.map((f, i) => (
                        <div key={i} className="text-xs bg-slate-50 dark:bg-slate-950 rounded-lg p-2.5 border border-slate-200 dark:border-slate-800 space-y-1">
                          <div className="font-semibold text-indigo-700 dark:text-indigo-300">问：{f.q}</div>
                          <div className="text-slate-700 dark:text-slate-300 whitespace-pre-wrap">
                            <InlineBoldText text={f.a} />
                          </div>
                        </div>
                      ))}
                      <div className="flex gap-2">
                        <input
                          id="fdc-followup-input"
                          name="fdc-followup-input"
                          aria-label="继续追问 FDC Agent"
                          value={followupInput}
                          onChange={(e) => setFollowupInput(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" && !e.nativeEvent.isComposing && !followupBusy) {
                              e.preventDefault();
                              handleFollowup();
                            }
                          }}
                          placeholder="例如：更换部件后需要跑几片控片？"
                          className="flex-1 min-w-0 bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-lg px-2.5 py-1 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-500 dark:placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus-visible:ring-indigo-500"
                        />
                        <button
                          type="button"
                          onClick={handleFollowup}
                          disabled={followupBusy || !followupInput.trim()}
                          className="px-3 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 dark:bg-indigo-600 dark:hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-medium shrink-0"
                        >
                          {followupBusy ? "追问中..." : "追问"}
                        </button>
                      </div>
                    </div>
                  )}

                  {analysisId && (
                    <div className="pt-3 border-t border-slate-200 dark:border-slate-800 space-y-2">
                      {(reviewDecision || promotedCaseId) && (
                        <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-600 dark:text-slate-300">
                          <span>EE 复核状态：</span>
                          {reviewDecision && (
                            <span
                              className={`px-1.5 py-0.5 rounded font-semibold ${
                                reviewDecision === "confirmed"
                                  ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-300"
                                  : "bg-red-100 text-red-700 dark:bg-red-500/20 dark:text-red-300"
                              }`}
                            >
                              {reviewDecision === "confirmed" ? "已确认" : "已驳回"}
                            </span>
                          )}
                          {promotedCaseId && (
                            <span className="px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-800 dark:bg-indigo-500/20 dark:text-indigo-300 font-mono font-semibold">
                              已沉淀 {promotedCaseId}
                            </span>
                          )}
                        </div>
                      )}
                      <div className="flex flex-wrap items-center gap-2">
                        <input
                          id="fdc-review-note"
                          name="fdc-review-note"
                          aria-label="EE 复核依据"
                          value={reviewNote}
                          onChange={(e) => setReviewNote(e.target.value)}
                          className="flex-1 min-w-0 w-full sm:w-auto sm:min-w-[180px] bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-lg px-2.5 py-1 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-500 dark:placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus-visible:ring-indigo-500"
                          placeholder="EE 复核依据..."
                        />
                        <button
                          type="button"
                          disabled={reviewBusy || promoteBusy || reviewDecision === "confirmed"}
                          onClick={() => handleReview("confirmed")}
                          className="px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-semibold flex items-center gap-1"
                        >
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          {reviewDecision === "confirmed" ? "已确认" : "确认"}
                        </button>
                        <button
                          type="button"
                          disabled={reviewBusy || promoteBusy || reviewDecision === "rejected"}
                          onClick={() => handleReview("rejected")}
                          className="px-2.5 py-1 rounded-lg bg-white dark:bg-slate-800 hover:bg-red-50 dark:hover:bg-red-900/60 disabled:opacity-50 disabled:cursor-not-allowed border border-slate-300 dark:border-slate-700 text-xs text-slate-700 dark:text-slate-200 flex items-center gap-1"
                        >
                          <XCircle className="w-3.5 h-3.5" />
                          {reviewDecision === "rejected" ? "已驳回" : "驳回"}
                        </button>
                        <button
                          type="button"
                          onClick={handlePromoteCase}
                          disabled={promoteBusy || reviewBusy || Boolean(promotedCaseId) || reviewDecision === "rejected"}
                          title={
                            reviewDecision === "rejected"
                              ? "当前分析已驳回，不可沉淀为 FDC 生效案例"
                              : promotedCaseId
                              ? `已沉淀为案例 ${promotedCaseId}`
                              : "将当前诊断结论沉淀至 FDC Case Memory"
                          }
                          className="px-2.5 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-semibold flex items-center gap-1"
                        >
                          <Pin className="w-3.5 h-3.5" />
                          {promoteBusy ? "沉淀中..." : promotedCaseId ? "已沉淀" : "沉淀案例"}
                        </button>
                      </div>
                      {reviewMsg.text && (
                        <div
                          role={reviewMsg.isError ? "alert" : "status"}
                          aria-live={reviewMsg.isError ? "assertive" : "polite"}
                          className={`text-xs flex flex-wrap items-center justify-between gap-2 ${
                            reviewMsg.isError
                              ? "text-red-600 dark:text-red-400"
                              : reviewMsg.isRejected
                              ? "text-amber-700 dark:text-amber-300"
                              : "text-emerald-700 dark:text-emerald-400"
                          }`}
                        >
                          <span>{reviewMsg.text}</span>
                          {promotedCaseId && !reviewMsg.isError && (
                            <button
                              type="button"
                              onClick={() => {
                                setFdcCaseTab("active");
                                setFdcCaseFilter("");
                                setExpandedFdcCase(promotedCaseId);
                                setSubTab("kb_settings");
                                loadKbAndSettings();
                              }}
                              className={`px-2 py-0.5 rounded bg-white dark:bg-slate-900 border text-[11px] font-semibold shrink-0 ${
                                reviewMsg.isRejected
                                  ? "border-amber-300 dark:border-amber-600 text-amber-800 dark:text-amber-300 hover:bg-amber-100 dark:hover:bg-amber-900/40"
                                  : "border-emerald-300 dark:border-emerald-600 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-100 dark:hover:bg-emerald-900/40"
                              }`}
                            >
                              {reviewMsg.isRejected ? "前往 FDC 案例库查看/作废" : "前往 FDC 案例库查看"}
                            </button>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              ) : !streaming ? (
                <div className="bg-white dark:bg-slate-900/60 border border-dashed border-slate-300 dark:border-slate-800 rounded-xl p-10 text-center text-sm text-slate-600 dark:text-slate-400">
                  点击顶部 <span className="font-semibold text-indigo-600 dark:text-indigo-300">「压力闭环 l2918」</span> 或「开始 FDC Agent 排障」，实时查看 5 工具流式推理轨迹、结构化排障方案、多轮追问与 EE 案例沉淀闭环。
                </div>
              ) : null}

              {toolTrace.length > 0 && (
                <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm">
                  <h3 className="text-xs font-semibold text-slate-800 dark:text-slate-200 mb-2 flex items-center gap-1.5">
                    <FileCode2 className="w-3.5 h-3.5 text-indigo-500" />
                    FDC 5 工具实时调用轨迹（{toolTrace.length} 次）
                  </h3>
                  <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
                    {toolTrace.map((t, i) => (
                      <details key={i} className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 text-xs">
                        <summary className="cursor-pointer rounded font-mono font-semibold text-sky-700 dark:text-sky-300 flex flex-wrap items-center justify-between gap-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500">
                          <span className="break-all">#{i + 1} · {t.tool || t.name || "tool_call"}</span>
                          <span className="text-[10px] font-sans font-normal text-slate-600 dark:text-slate-400">
                            {t.elapsed_ms != null ? `${t.elapsed_ms}ms · ` : ""}点击展开参数/返回
                          </span>
                        </summary>
                        <pre className="mt-1.5 pt-1.5 border-t border-slate-200 dark:border-slate-800 text-[11px] font-mono text-slate-600 dark:text-slate-400 whitespace-pre-wrap break-all max-h-40 overflow-y-auto">
                          {JSON.stringify(t.result || t.args || t, null, 2)}
                        </pre>
                      </details>
                    ))}
                  </div>
                </div>
              )}
            </section>
          </div>
      </div>
    </div>
  );
}
