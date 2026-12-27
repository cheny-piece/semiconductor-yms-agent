import React, { useEffect, useRef, useState } from "react";
import {
  ArchiveRestore,
  ArrowUpRight,
  Ban,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Download,
  FlaskConical,
  Link2,
  RefreshCw,
  Search,
  Settings,
  ShieldAlert,
  X,
  XCircle,
} from "lucide-react";
import {
  applyExternalReviewSync,
  normalizeAnalysisRecord,
  patchPinnedAnalysisReview,
  shouldConsumeFocusCaseTarget,
} from "../utils/analysisLocate.js";
import { resolveLinkedCaseStatus } from "../utils/caseFeedback.js";
import { readHttpError } from "../utils/httpError.js";
import { shouldHandleChildEscape } from "../utils/focusTrap.js";

const KB_QUICK_TAGS = ["Edge-Ring", "Scratch", "Center", "Donut", "聚焦环"];

const REJECT_REASONS = ["视觉误判", "共性归因偏差", "SQL下钻逻辑偏差", "工艺建议不准确"];

const AUDIT_STATUS_META = {
  pending_review: {
    label: "待复核",
    cls: "bg-amber-100 text-amber-800 dark:bg-amber-500/20 dark:text-amber-300",
  },
  confirmed: {
    label: "已确认",
    cls: "bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-300",
  },
  rejected: {
    label: "已驳回",
    cls: "bg-red-100 text-red-700 dark:bg-red-500/20 dark:text-red-300",
  },
  fast_pass: {
    label: "0-Token 已放行",
    cls: "bg-sky-100 text-sky-800 dark:bg-sky-500/20 dark:text-sky-300",
  },
};

function formatLocalTime(isoStr) {
  if (!isoStr) return "";
  const raw = String(isoStr).trim();
  const normalized = /[zZ]|[+-]\d{2}:?\d{2}$/.test(raw) ? raw : `${raw}Z`;
  const d = new Date(normalized);
  if (Number.isNaN(d.getTime())) {
    return raw.slice(5, 16).replace("T", " ");
  }
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

export default function YmsCaseKnowledgeView({
  casesData,
  casesError = "",
  onRefreshCases,
  active = true,
  modalBlocked = false,
  onOpenAnalysisInWorkbench,
  onAnalysisReviewed,
  onCaseStatusChanged,
  externalReviewSync,
  focusCaseTarget = null,
  onFocusCaseConsumed,
}) {
  const [caseTab, setCaseTab] = useState("active");
  const [caseFilter, setCaseFilter] = useState("");
  const [expandedId, setExpandedId] = useState(null);
  const [highlightCaseId, setHighlightCaseId] = useState(null);
  const [revokeTarget, setRevokeTarget] = useState(null);
  const [revokeReason, setRevokeReason] = useState("误操作沉淀或工艺已变更");
  const [actionBusy, setActionBusy] = useState(false);
  const [actionMsg, setActionMsg] = useState({ text: "", isError: false });

  const [kbQuery, setKbQuery] = useState("Edge-Ring 聚焦环");
  const [kbHits, setKbHits] = useState([]);
  const [kbLoading, setKbLoading] = useState(false);
  const [kbSearched, setKbSearched] = useState(false);
  const [kbError, setKbError] = useState("");

  const [recentAnalyses, setRecentAnalyses] = useState([]);
  const [auditSummary, setAuditSummary] = useState(null);
  const [auditFilter, setAuditFilter] = useState("all");
  const [auditLoading, setAuditLoading] = useState(false);
  const [expandedAnalysisId, setExpandedAnalysisId] = useState(null);
  const [highlightAnalysisId, setHighlightAnalysisId] = useState(null);
  const [rejectTargetId, setRejectTargetId] = useState(null);
  const [rejectReason, setRejectReason] = useState(REJECT_REASONS[0]);
  const [auditBusyId, setAuditBusyId] = useState(null);
  const [openingAnalysisId, setOpeningAnalysisId] = useState(null);
  const [auditActionMsg, setAuditActionMsg] = useState({ text: "", isError: false, isRejected: false });

  const [replayOpen, setReplayOpen] = useState(false);
  const [replayData, setReplayData] = useState(null);
  const [replayLoading, setReplayLoading] = useState(false);
  const [replayError, setReplayError] = useState("");
  const [pinnedAnalysis, setPinnedAnalysis] = useState(null);
  const [ymsSettings, setYmsSettings] = useState(null);
  const [settingsLoading, setSettingsLoading] = useState(false);
  const [settingsError, setSettingsError] = useState("");

  const revokeTriggerRefs = useRef({});
  const revokeInputRef = useRef(null);
  const rejectTriggerRefs = useRef({});
  const rejectSelectRef = useRef(null);
  const auditAbortRef = useRef(null);
  const kbAbortRef = useRef(null);
  const replayAbortRef = useRef(null);
  const locateAbortRef = useRef(null);
  const settingsAbortRef = useRef(null);
  const caseCardRefs = useRef({});
  const analysisCardRefs = useRef({});
  const pendingScrollCaseRef = useRef(null);
  const pendingScrollAnalysisRef = useRef(null);
  const lastConsumedFocusKeyRef = useRef(null);
  const actionBusyRef = useRef(false);
  const auditBusyRef = useRef(false);
  const openingAnalysisRef = useRef(false);
  const recentAnalysesRef = useRef([]);
  recentAnalysesRef.current = recentAnalyses;
  const pinnedAnalysisRef = useRef(null);
  pinnedAnalysisRef.current = pinnedAnalysis;
  const auditSummaryRef = useRef(null);
  auditSummaryRef.current = auditSummary;
  const auditFilterRef = useRef("all");
  auditFilterRef.current = auditFilter;
  const activeRef = useRef(active);
  activeRef.current = active;
  const replayOpenRef = useRef(false);
  replayOpenRef.current = replayOpen;
  const kbSearchedRef = useRef(false);
  kbSearchedRef.current = kbSearched;
  const kbQueryRef = useRef(kbQuery);
  kbQueryRef.current = kbQuery;

  useEffect(() => {
    return () => {
      auditAbortRef.current?.abort();
      kbAbortRef.current?.abort();
      replayAbortRef.current?.abort();
      locateAbortRef.current?.abort();
      settingsAbortRef.current?.abort();
    };
  }, []);

  const closeRevokePopover = (caseId, restoreFocus = false) => {
    setRevokeTarget(null);
    if (restoreFocus && caseId) {
      window.setTimeout(() => {
        const btn = revokeTriggerRefs.current[caseId];
        if (btn && btn.isConnected && btn.getClientRects().length > 0) {
          btn.focus({ preventScroll: true });
        }
      }, 0);
    }
  };

  const closeRejectPopover = (analysisId, restoreFocus = false) => {
    setRejectTargetId(null);
    if (restoreFocus && analysisId) {
      window.setTimeout(() => {
        const btn = rejectTriggerRefs.current[analysisId];
        if (btn && btn.isConnected && btn.getClientRects().length > 0) {
          btn.focus({ preventScroll: true });
        }
      }, 0);
    }
  };

  useEffect(() => {
    if (!active || !revokeTarget) return undefined;
    if (!shouldHandleChildEscape({ active, hasTarget: Boolean(revokeTarget), modalBlocked })) {
      return undefined;
    }
    const t = window.setTimeout(() => {
      revokeInputRef.current?.focus({ preventScroll: true });
    }, 0);
    return () => window.clearTimeout(t);
  }, [active, revokeTarget, modalBlocked]);

  useEffect(() => {
    if (!active || !rejectTargetId) return undefined;
    if (!shouldHandleChildEscape({ active, hasTarget: Boolean(rejectTargetId), modalBlocked })) {
      return undefined;
    }
    const t = window.setTimeout(() => {
      rejectSelectRef.current?.focus({ preventScroll: true });
    }, 0);
    return () => window.clearTimeout(t);
  }, [active, rejectTargetId, modalBlocked]);

  useEffect(() => {
    if (!active || (!revokeTarget && !rejectTargetId)) return undefined;
    if (
      !shouldHandleChildEscape({
        active,
        hasTarget: Boolean(revokeTarget || rejectTargetId),
        modalBlocked,
      })
    ) {
      return undefined;
    }
    const onKeyDown = (e) => {
      if (e.key !== "Escape" || e.isComposing) return;
      e.preventDefault();
      if (rejectTargetId) closeRejectPopover(rejectTargetId, true);
      if (revokeTarget) closeRevokePopover(revokeTarget, true);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [active, revokeTarget, rejectTargetId, modalBlocked]);

  const loadKb = async (q = "") => {
    if (kbAbortRef.current) {
      kbAbortRef.current.abort();
    }
    const controller = new AbortController();
    kbAbortRef.current = controller;
    setKbLoading(true);
    setKbSearched(true);
    setKbError("");
    try {
      const r = await fetch(`/api/yms/knowledge/search?q=${encodeURIComponent(q)}&top_k=5`, {
        signal: controller.signal,
      });
      if (!r.ok) {
        throw new Error(await readHttpError(r));
      }
      const d = await r.json();
      if (kbAbortRef.current === controller) {
        setKbHits(d.results || []);
      }
    } catch (e) {
      if (e.name !== "AbortError" && kbAbortRef.current === controller) {
        setKbError(`知识库检索失败：${e.message}`);
      }
    } finally {
      if (kbAbortRef.current === controller) {
        kbAbortRef.current = null;
        setKbLoading(false);
      }
    }
  };

  const loadRecentAnalyses = async (statusOverride) => {
    const st = statusOverride ?? auditFilter;
    if (auditAbortRef.current) {
      auditAbortRef.current.abort();
    }
    const controller = new AbortController();
    auditAbortRef.current = controller;
    setAuditLoading(true);
    try {
      const params = new URLSearchParams({ limit: "20" });
      if (st && st !== "all") params.set("status", st);
      const r = await fetch(`/api/yms/analyses?${params.toString()}`, {
        signal: controller.signal,
      });
      if (!r.ok) {
        throw new Error(await readHttpError(r));
      }
      const d = await r.json();
      if (auditAbortRef.current !== controller) return null;
      const list = d.analyses || [];
      setRecentAnalyses(list);
      if (d.summary) setAuditSummary(d.summary);
      setAuditActionMsg((prev) => (prev.isError ? { text: "", isError: false } : prev));
      return list;
    } catch (e) {
      if (e.name !== "AbortError" && auditAbortRef.current === controller) {
        setAuditActionMsg({ text: `审计队列加载失败：${e.message}`, isError: true });
      }
      return null;
    } finally {
      if (auditAbortRef.current === controller) {
        auditAbortRef.current = null;
        setAuditLoading(false);
      }
    }
  };

  const loadBadCaseReplay = async () => {
    if (replayAbortRef.current) {
      replayAbortRef.current.abort();
    }
    const controller = new AbortController();
    replayAbortRef.current = controller;
    setReplayLoading(true);
    setReplayError("");
    try {
      const r = await fetch("/api/yms/analyses/bad-cases/replay?limit=20", {
        signal: controller.signal,
      });
      if (!r.ok) {
        throw new Error(await readHttpError(r));
      }
      const d = await r.json();
      if (replayAbortRef.current === controller) {
        setReplayData(d);
      }
    } catch (e) {
      if (e.name !== "AbortError" && replayAbortRef.current === controller) {
        setReplayError(`Bad Case 离线回放加载失败：${e.message}`);
      }
    } finally {
      if (replayAbortRef.current === controller) {
        replayAbortRef.current = null;
        setReplayLoading(false);
      }
    }
  };

  const toggleReplayPanel = () => {
    setReplayOpen((prev) => !prev);
  };

  const loadYmsSettings = async () => {
    if (settingsAbortRef.current) {
      settingsAbortRef.current.abort();
    }
    const controller = new AbortController();
    settingsAbortRef.current = controller;
    setSettingsLoading(true);
    setSettingsError("");
    try {
      const r = await fetch("/api/yms/settings", { signal: controller.signal });
      if (!r.ok) {
        throw new Error(await readHttpError(r));
      }
      const d = await r.json();
      if (settingsAbortRef.current === controller) {
        setYmsSettings(d);
      }
    } catch (e) {
      if (e.name !== "AbortError" && settingsAbortRef.current === controller) {
        setSettingsError(`实时参数加载失败：${e.message}`);
      }
    } finally {
      if (settingsAbortRef.current === controller) {
        settingsAbortRef.current = null;
        setSettingsLoading(false);
      }
    }
  };

  useEffect(() => {
    if (active) {
      loadRecentAnalyses(auditFilter);
    }
    return () => {
      auditAbortRef.current?.abort();
    };
  }, [active, auditFilter]);

  useEffect(() => {
    if (active) {
      loadYmsSettings();
    }
    return () => {
      settingsAbortRef.current?.abort();
    };
  }, [active]);

  useEffect(() => {
    if (active && replayOpen) {
      loadBadCaseReplay();
    }
    return () => {
      replayAbortRef.current?.abort();
    };
  }, [active, replayOpen]);

  useEffect(() => {
    if (!externalReviewSync?.analysisId || !externalReviewSync?.decision) return;
    const synced = applyExternalReviewSync({
      recentAnalyses: recentAnalysesRef.current,
      pinnedAnalysis: pinnedAnalysisRef.current,
      auditSummary: auditSummaryRef.current,
      auditFilter: auditFilterRef.current,
      sync: externalReviewSync,
    });
    if (!synced.changed) return;
    setRecentAnalyses(synced.recentAnalyses);
    setPinnedAnalysis(synced.pinnedAnalysis);
    if (synced.auditSummary !== auditSummaryRef.current) {
      setAuditSummary(synced.auditSummary);
    }
    if (activeRef.current && synced.needsReload) {
      loadRecentAnalyses(auditFilterRef.current);
      if (replayOpenRef.current) {
        loadBadCaseReplay();
      }
    }
  }, [externalReviewSync]);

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
    if (actionBusy) return;
    if (actionBusyRef.current) return;
    actionBusyRef.current = true;
    setActionBusy(true);
    setActionMsg({ text: "", isError: false });
    try {
      const r = await fetch(`/api/yms/cases/${encodeURIComponent(caseId)}/revoke`, {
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
        onCaseStatusChanged?.(caseId, "revoked");
        await Promise.all([onRefreshCases(), loadRecentAnalyses(auditFilterRef.current)]);
        if (kbSearchedRef.current) await loadKb(kbQueryRef.current);
      } else {
        setActionMsg({ text: `作废失败：${await readHttpError(r)}`, isError: true });
      }
    } catch (e) {
      setActionMsg({ text: `作废请求异常：${e.message}`, isError: true });
    } finally {
      actionBusyRef.current = false;
      setActionBusy(false);
    }
  };

  const handleRestore = async (caseId) => {
    if (actionBusy) return;
    if (actionBusyRef.current) return;
    actionBusyRef.current = true;
    setActionBusy(true);
    setActionMsg({ text: "", isError: false });
    try {
      const r = await fetch(`/api/yms/cases/${encodeURIComponent(caseId)}/restore`, { method: "POST" });
      if (r.ok) {
        setActionMsg({
          text: `已恢复案例 ${caseId} 为生效状态，可重新参与 YMS Agent 检索召回。`,
          isError: false,
        });
        onCaseStatusChanged?.(caseId, "active");
        await Promise.all([onRefreshCases(), loadRecentAnalyses(auditFilterRef.current)]);
        if (kbSearchedRef.current) await loadKb(kbQueryRef.current);
      } else {
        setActionMsg({ text: `恢复失败：${await readHttpError(r)}`, isError: true });
      }
    } catch (e) {
      setActionMsg({ text: `恢复请求异常：${e.message}`, isError: true });
    } finally {
      actionBusyRef.current = false;
      setActionBusy(false);
    }
  };

  const handleInlineReview = async (analysisId, decision) => {
    if (auditBusyId) return;
    if (auditBusyRef.current) return;
    const submittedRejectReason = decision === "rejected" ? rejectReason : null;
    auditBusyRef.current = true;
    setAuditBusyId(analysisId);
    setAuditActionMsg({ text: "", isError: false, isRejected: false });
    try {
      const r = await fetch(`/api/yms/analyses/${encodeURIComponent(analysisId)}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decision,
          rejection_reason: submittedRejectReason,
        }),
      });
      if (r.ok) {
        const d = await r.json().catch(() => ({}));
        if (decision === "confirmed") {
          setAuditActionMsg({
            text: d.merged
              ? `已确认复核，自动去重合并至左侧生效案例 ${d.case_id}（命中次数 +1）。`
              : `已确认复核并沉淀为新案例 ${d.case_id}，已即时进入左侧 Case Memory 召回库。`,
            isError: false,
            isRejected: false,
          });
          if (d.case_id) {
            setCaseTab("active");
            setCaseFilter("");
            setExpandedId(d.case_id);
            setHighlightCaseId(d.case_id);
            pendingScrollCaseRef.current = d.case_id;
          }
        } else {
          const revokedHint =
            Array.isArray(d.revoked_case_ids) && d.revoked_case_ids.length > 0
              ? `，并已同步作废关联生效案例 ${d.revoked_case_ids.join(" / ")} 防止记忆污染`
              : "";
          setAuditActionMsg({
            text: `已驳回 ${analysisId}（原因：${submittedRejectReason}）${revokedHint}，已计入 Bad Case 标注集可供导出优化。`,
            isError: false,
            isRejected: true,
          });
        }
        setPinnedAnalysis((prev) =>
          patchPinnedAnalysisReview(prev, analysisId, decision, {
            caseId: d.case_id || null,
            rejectionReason: submittedRejectReason,
          })
        );
        onAnalysisReviewed?.(analysisId, decision, {
          caseId: d.case_id || null,
          rejectionReason: submittedRejectReason,
        });
        setRejectTargetId((prev) => (prev === analysisId ? null : prev));
        await Promise.all([loadRecentAnalyses(auditFilterRef.current), onRefreshCases()]);
        if (kbSearchedRef.current) await loadKb(kbQueryRef.current);
        if (replayOpenRef.current) await loadBadCaseReplay();
      } else {
        setAuditActionMsg({
          text: `复核提交失败：${await readHttpError(r)}`,
          isError: true,
          isRejected: false,
        });
      }
    } catch (e) {
      setAuditActionMsg({ text: `复核请求异常：${e.message}`, isError: true, isRejected: false });
    } finally {
      auditBusyRef.current = false;
      setAuditBusyId(null);
    }
  };

  const handleOpenInWorkbench = async (analysisId) => {
    if (!onOpenAnalysisInWorkbench || !analysisId || openingAnalysisId) return;
    if (openingAnalysisRef.current) return;
    openingAnalysisRef.current = true;
    setOpeningAnalysisId(analysisId);
    setAuditActionMsg((prev) => (prev.isError ? { text: "", isError: false } : prev));
    try {
      const res = await onOpenAnalysisInWorkbench(analysisId);
      if (res && res.ok === false && !res.aborted) {
        setAuditActionMsg({
          text: `工作台回看加载失败：${res.error || "未知错误"}`,
          isError: true,
        });
      }
    } catch (e) {
      setAuditActionMsg({
        text: `工作台回看加载失败：${e.message || e}`,
        isError: true,
      });
    } finally {
      openingAnalysisRef.current = false;
      setOpeningAnalysisId(null);
    }
  };

  const locateCase = (caseId) => {
    if (!caseId) return;
    const isRevoked = revokedCases.some((c) => c.case_id === caseId);
    const targetTab = isRevoked ? "revoked" : "active";
    const alreadyVisible = caseTab === targetTab && !caseFilter.trim();
    setCaseTab(targetTab);
    setCaseFilter("");
    setExpandedId(caseId);
    setHighlightCaseId(caseId);
    pendingScrollCaseRef.current = caseId;
    if (alreadyVisible && caseCardRefs.current[caseId]) {
      pendingScrollCaseRef.current = null;
      caseCardRefs.current[caseId].scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    if (!allCases.some((c) => c.case_id === caseId)) {
      onRefreshCases?.();
    }
  };

  const handleAuditFilterChange = (nextFilter) => {
    if (locateAbortRef.current) {
      locateAbortRef.current.abort();
      locateAbortRef.current = null;
    }
    pendingScrollAnalysisRef.current = null;
    setPinnedAnalysis(null);
    setHighlightAnalysisId(null);
    setAuditFilter(nextFilter);
  };

  const locateAnalysis = async (analysisId, linkedCaseId = null) => {
    if (!analysisId) return;
    if (locateAbortRef.current) {
      locateAbortRef.current.abort();
      locateAbortRef.current = null;
    }
    setAuditActionMsg({ text: "", isError: false });
    setExpandedAnalysisId(analysisId);
    setHighlightAnalysisId(analysisId);
    pendingScrollAnalysisRef.current = analysisId;

    const alreadyInRecent = recentAnalyses.some((a) => a.analysis_id === analysisId);
    if (auditFilter !== "all") {
      setAuditFilter("all");
    }
    if (alreadyInRecent && auditFilter === "all") {
      const el = analysisCardRefs.current[analysisId];
      if (el) {
        pendingScrollAnalysisRef.current = null;
        el.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
      return;
    }

    const controller = new AbortController();
    locateAbortRef.current = controller;
    try {
      const r = await fetch(`/api/yms/analyses/${encodeURIComponent(analysisId)}`, {
        signal: controller.signal,
      });
      if (!r.ok) {
        throw new Error(await readHttpError(r));
      }
      const rec = await r.json();
      if (locateAbortRef.current !== controller) return;
      const normalized = normalizeAnalysisRecord(rec, linkedCaseId);
      if (normalized) {
        setPinnedAnalysis(normalized);
        pendingScrollAnalysisRef.current = analysisId;
      }
    } catch (e) {
      if (e.name !== "AbortError" && locateAbortRef.current === controller) {
        setAuditActionMsg({ text: `定位审计记录失败：${e.message}`, isError: true });
      }
    } finally {
      if (locateAbortRef.current === controller) {
        locateAbortRef.current = null;
      }
    }
  };

  const isPinnedExtra = Boolean(
    pinnedAnalysis &&
      (auditFilter === "all" || pinnedAnalysis.status === auditFilter) &&
      !recentAnalyses.some((a) => a.analysis_id === pinnedAnalysis.analysis_id)
  );
  const displayedAnalyses = isPinnedExtra ? [pinnedAnalysis, ...recentAnalyses] : recentAnalyses;

  useEffect(() => {
    const decision = shouldConsumeFocusCaseTarget(
      active,
      focusCaseTarget,
      lastConsumedFocusKeyRef.current
    );
    if (!decision.shouldConsume) return;
    lastConsumedFocusKeyRef.current = decision.key;
    locateCase(focusCaseTarget.caseId);
    onFocusCaseConsumed?.(focusCaseTarget);
  }, [active, focusCaseTarget]);

  useEffect(() => {
    const targetId = pendingScrollCaseRef.current;
    if (!targetId) return;
    const matched = allCases.find((c) => c.case_id === targetId);
    if (matched) {
      const targetTab = matched.status === "revoked" ? "revoked" : "active";
      if (caseTab !== targetTab) {
        setCaseTab(targetTab);
        return;
      }
    }
    const el = caseCardRefs.current[targetId];
    if (el) {
      pendingScrollCaseRef.current = null;
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [highlightCaseId, caseTab, caseFilter, casesData, visibleCases.length]);

  useEffect(() => {
    const targetId = pendingScrollAnalysisRef.current;
    if (!targetId) return;
    const el = analysisCardRefs.current[targetId];
    if (el) {
      pendingScrollAnalysisRef.current = null;
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [highlightAnalysisId, auditFilter, recentAnalyses, pinnedAnalysis]);

  const filterTabs = [
    { id: "all", label: "全部", count: auditSummary?.total_analyses },
    { id: "pending_review", label: "待复核", count: auditSummary?.pending_count },
    { id: "confirmed", label: "已确认", count: auditSummary?.confirmed_count },
    { id: "rejected", label: "已驳回", count: auditSummary?.rejected_count },
    { id: "fast_pass", label: "已放行", count: auditSummary?.fast_pass_count },
  ];

  return (
    <div className="p-3 sm:p-5 max-w-[1500px] w-full mx-auto grid grid-cols-1 lg:grid-cols-12 gap-4 sm:gap-5">
      {/* Left 7 cols: Knowledge Search (top) + Case Memory Governance (bottom) */}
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
                  type="button"
                  key={tag}
                  disabled={kbLoading}
                  onClick={() => {
                    setKbQuery(tag);
                    loadKb(tag);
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
              id="yms-kb-search"
              name="yms-kb-search"
              aria-label="检索 YMS 工艺知识库"
              value={kbQuery}
              onChange={(e) => setKbQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.nativeEvent?.isComposing && !kbLoading) {
                  e.preventDefault();
                  loadKb(kbQuery);
                }
              }}
              placeholder="输入缺陷模式或工艺关键词（如 Edge-Ring 聚焦环 Scratch）"
              className="flex-1 min-w-0 bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-1.5 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-500 dark:placeholder:text-slate-400 focus:outline-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            />
            <button
              type="button"
              onClick={() => loadKb(kbQuery)}
              disabled={kbLoading}
              className="px-3.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold shrink-0 disabled:opacity-50 disabled:cursor-not-allowed"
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
              未检索到与「{kbQuery.trim() || "当前条件"}」相关的工艺机理手册或生效案例。
            </div>
          )}
          {kbHits.length > 0 && (
            <div className="space-y-2 max-h-[280px] overflow-y-auto pr-1">
              {kbHits.map((h, idx) => (
                <div
                  key={idx}
                  className={`p-2.5 rounded-lg border text-xs space-y-1 ${
                    h.source === "rejected_pitfall"
                      ? "bg-amber-50/70 dark:bg-amber-950/20 border-amber-300 dark:border-amber-500/40"
                      : "bg-slate-50 dark:bg-slate-950 border-slate-200 dark:border-slate-800"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="min-w-0 break-words font-semibold text-slate-800 dark:text-slate-100">{h.title}</span>
                    <span
                      className={`font-mono text-[10px] px-1.5 py-0.5 rounded shrink-0 ${
                        h.source === "verified_case_memory"
                          ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-300"
                          : h.source === "rejected_pitfall"
                          ? "bg-amber-100 text-amber-800 dark:bg-amber-500/20 dark:text-amber-300"
                          : "bg-indigo-100 text-indigo-800 dark:bg-indigo-500/20 dark:text-indigo-300"
                      }`}
                    >
                      {h.evidence_id}
                    </span>
                  </div>
                  <p className="text-slate-600 dark:text-slate-400 leading-relaxed">{h.mechanism}</p>
                  {h.wat_signature && (
                    <div
                      className={`text-[11px] ${
                        h.source === "rejected_pitfall"
                          ? "text-amber-800 dark:text-amber-300"
                          : "text-sky-700 dark:text-sky-300"
                      }`}
                    >
                      {h.source === "rejected_pitfall" ? h.wat_signature : `WAT/特征：${h.wat_signature}`}
                    </div>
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
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                aria-pressed={caseTab === "active"}
                onClick={() => {
                  pendingScrollCaseRef.current = null;
                  setCaseTab("active");
                }}
                className={`px-2.5 py-0.5 rounded-lg text-[11px] font-semibold transition ${
                  caseTab === "active"
                    ? "bg-emerald-600 text-white"
                    : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700"
                }`}
              >
                生效中 ({casesData?.active_count ?? activeCases.length})
              </button>
              <button
                type="button"
                aria-pressed={caseTab === "revoked"}
                onClick={() => {
                  pendingScrollCaseRef.current = null;
                  setCaseTab("revoked");
                }}
                className={`px-2.5 py-0.5 rounded-lg text-[11px] font-semibold transition ${
                  caseTab === "revoked"
                    ? "bg-slate-700 text-white dark:bg-slate-600"
                    : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700"
                }`}
              >
                已作废 ({casesData?.revoked_count ?? revokedCases.length})
              </button>
              <button
                type="button"
                onClick={() => {
                  onRefreshCases();
                  loadRecentAnalyses(auditFilter);
                }}
                disabled={auditLoading}
                className="px-2 py-0.5 rounded-lg border border-slate-300 dark:border-slate-700 text-[11px] text-slate-600 dark:text-slate-300 flex items-center gap-1 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                <RefreshCw className={`w-3 h-3 ${auditLoading ? "animate-spin" : ""}`} />
                刷新
              </button>
            </div>
          </div>

          <input
            id="yms-case-filter"
            name="yms-case-filter"
            aria-label="筛选 YMS 案例"
            value={caseFilter}
            onChange={(e) => {
              pendingScrollCaseRef.current = null;
              setCaseFilter(e.target.value);
            }}
            placeholder="按案例号 / 缺陷模式 / 机台筛选..."
            className="w-full bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-1.5 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-500 dark:placeholder:text-slate-400 focus:outline-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          />

          {casesError && (
            <div
              role="alert"
              aria-live="assertive"
              className="p-2.5 rounded-lg border bg-red-50 dark:bg-red-950/40 border-red-300 dark:border-red-500/40 text-xs text-red-700 dark:text-red-200 flex flex-wrap items-center justify-between gap-2"
            >
              <span>{casesError}</span>
              <button
                type="button"
                onClick={() => onRefreshCases?.()}
                className="px-2 py-0.5 rounded bg-white dark:bg-slate-900 border border-red-300 dark:border-red-700 text-[11px] font-medium hover:bg-red-100 dark:hover:bg-red-900/40"
              >
                重试
              </button>
            </div>
          )}

          {actionMsg.text && (
            <div
              role={actionMsg.isError ? "alert" : "status"}
              aria-live={actionMsg.isError ? "assertive" : "polite"}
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
            <div className="p-6 text-center text-xs text-slate-600 dark:text-slate-400 border border-dashed border-slate-300 dark:border-slate-700 rounded-lg">
              {caseFilter.trim()
                ? `没有匹配「${caseFilter.trim()}」的案例，请清空筛选词查看全部。`
                : caseTab === "active"
                ? "暂无生效中的沉淀案例，可在右侧「待复核队列」或工作台确认归因后自动沉淀（同机台同缺陷自动去重合并）。"
                : "暂无已作废案例。"}
            </div>
          ) : (
            <div className="space-y-2.5">
              {visibleCases.map((c) => {
                const isExpanded = expandedId === c.case_id;
                const isRevoked = c.status === "revoked";
                const isHighlighted = highlightCaseId === c.case_id;
                return (
                  <div
                    key={c.case_id}
                    ref={(el) => {
                      if (el) caseCardRefs.current[c.case_id] = el;
                      else delete caseCardRefs.current[c.case_id];
                    }}
                    className={`p-3 rounded-lg border text-xs transition ${
                      isHighlighted
                        ? "ring-2 ring-indigo-500/50 border-indigo-400 dark:border-indigo-500 bg-indigo-50/40 dark:bg-indigo-950/20"
                        : isRevoked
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
                      <div className="flex flex-wrap items-center gap-1.5">
                        <button
                          type="button"
                          aria-expanded={isExpanded}
                          onClick={() => setExpandedId(isExpanded ? null : c.case_id)}
                          className="px-2 py-0.5 rounded border border-slate-300 dark:border-slate-700 text-[11px] text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 flex items-center gap-0.5"
                        >
                          {isExpanded ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
                          {isExpanded ? "收起" : "全文"}
                        </button>
                        {!isRevoked ? (
                          <button
                            ref={(el) => {
                              if (el) revokeTriggerRefs.current[c.case_id] = el;
                              else delete revokeTriggerRefs.current[c.case_id];
                            }}
                            type="button"
                            aria-expanded={revokeTarget === c.case_id}
                            aria-controls={`yms-revoke-panel-${c.case_id}`}
                            onClick={() => {
                              if (revokeTarget === c.case_id) {
                                closeRevokePopover(c.case_id, false);
                              } else {
                                setRevokeTarget(c.case_id);
                                setRevokeReason("误操作沉淀或工艺已变更");
                              }
                            }}
                            disabled={actionBusy}
                            className="px-2 py-0.5 rounded border border-red-300 dark:border-red-500/40 bg-red-50 dark:bg-red-950/30 text-red-700 dark:text-red-300 text-[11px] font-medium flex items-center gap-1 hover:bg-red-100 dark:hover:bg-red-900/40 disabled:opacity-50 disabled:cursor-not-allowed"
                          >
                            <Ban className="w-3 h-3" />
                            作废下线
                          </button>
                        ) : (
                          <button
                            type="button"
                            onClick={() => handleRestore(c.case_id)}
                            disabled={actionBusy}
                            className="px-2 py-0.5 rounded border border-emerald-300 dark:border-emerald-500/40 bg-emerald-50 dark:bg-emerald-950/30 text-emerald-700 dark:text-emerald-300 text-[11px] font-medium flex items-center gap-1 hover:bg-emerald-100 dark:hover:bg-emerald-900/40 disabled:opacity-50 disabled:cursor-not-allowed"
                          >
                            <ArchiveRestore className="w-3 h-3" />
                            恢复生效
                          </button>
                        )}
                      </div>
                    </div>

                    <p className={`mt-1.5 leading-relaxed ${isRevoked ? "line-through text-slate-600 dark:text-slate-400" : "text-slate-700 dark:text-slate-300"} ${isExpanded ? "" : "line-clamp-3"}`}>
                      {c.summary}
                    </p>

                    {isRevoked && c.revoked_reason && (
                      <div className="mt-1.5 text-[11px] text-red-700 dark:text-red-300 flex items-center gap-1">
                        <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                        作废原因：{c.revoked_reason}（{formatLocalTime(c.revoked_at)}）
                      </div>
                    )}

                    {isExpanded && (
                      <div className="mt-2 pt-2 border-t border-slate-200 dark:border-slate-800 space-y-1.5 text-[11px] text-slate-600 dark:text-slate-400">
                        <div>
                          <span className="font-semibold text-slate-700 dark:text-slate-200">D5 纠正措施：</span>
                          {c.corrective_action}
                        </div>
                        <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] text-slate-600 dark:text-slate-400">
                          <span>
                            来源分析 ID: {c.analysis_id} · 沉淀时间: {formatLocalTime(c.created_at)}
                          </span>
                          {c.analysis_id && (
                            <button
                              type="button"
                              onClick={() => locateAnalysis(c.analysis_id, c.case_id)}
                              className="font-sans text-[11px] text-indigo-600 dark:text-indigo-400 hover:underline flex items-center gap-0.5"
                            >
                              <Link2 className="w-3 h-3" />
                              定位审计记录
                            </button>
                          )}
                        </div>
                      </div>
                    )}

                    {revokeTarget === c.case_id && !isRevoked && (
                      <div
                        id={`yms-revoke-panel-${c.case_id}`}
                        role="region"
                        aria-label={`作废案例 ${c.case_id} 确认`}
                        onKeyDown={(e) => {
                          if (e.key === "Escape" && !e.nativeEvent?.isComposing) {
                            e.preventDefault();
                            e.stopPropagation();
                            closeRevokePopover(c.case_id, true);
                          }
                        }}
                        className="mt-2.5 pt-2.5 border-t border-red-200 dark:border-red-900/50 flex flex-wrap items-center gap-2"
                      >
                        <input
                          ref={revokeInputRef}
                          id={`yms-revoke-reason-${c.case_id}`}
                          name={`yms-revoke-reason-${c.case_id}`}
                          aria-label="作废原因"
                          value={revokeReason}
                          onChange={(e) => setRevokeReason(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" && !e.nativeEvent?.isComposing && !actionBusy) {
                              e.preventDefault();
                              handleRevoke(c.case_id);
                            }
                          }}
                          placeholder="输入作废原因（保留审计留痕 · Esc 取消）"
                          className="flex-1 min-w-0 w-full sm:w-auto sm:min-w-[200px] bg-white dark:bg-slate-900 border border-red-300 dark:border-red-700 rounded px-2.5 py-1 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-500 dark:placeholder:text-slate-400 focus:outline-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                        />
                        <button
                          type="button"
                          onClick={() => handleRevoke(c.case_id)}
                          disabled={actionBusy}
                          className="px-3 py-1 rounded bg-red-600 hover:bg-red-500 text-white text-xs font-semibold disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                          确认作废
                        </button>
                        <button
                          type="button"
                          onClick={() => closeRevokePopover(c.case_id, true)}
                          className="px-2 py-1 rounded text-xs text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-800"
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

      {/* Right 5 cols: Routing Thresholds (top) + HITL Review Inbox & Audit Flywheel (bottom) */}
      <section className="lg:col-span-5 space-y-4">
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-bold text-slate-800 dark:text-slate-100 flex items-center gap-1.5">
              <Settings className="w-4 h-4 text-amber-500" />
              YMS 视觉路由与共性判定参数（WM-811K）
            </h3>
            <div className="flex items-center gap-1.5">
              <span
                className={`px-1.5 py-0.5 rounded text-[10px] font-medium ${
                  ymsSettings
                    ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-300"
                    : "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300"
                }`}
              >
                {settingsLoading ? "同步中..." : ymsSettings ? "后端实时配置" : "未加载"}
              </span>
              <button
                type="button"
                onClick={loadYmsSettings}
                disabled={settingsLoading}
                aria-label="刷新 YMS 实时参数"
                className="p-1 rounded border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                <RefreshCw className={`w-3 h-3 ${settingsLoading ? "animate-spin" : ""}`} />
              </button>
            </div>
          </div>
          {settingsError && (
            <div
              role="alert"
              aria-live="assertive"
              className="p-2 rounded-lg bg-red-50 dark:bg-red-950/40 border border-red-300 dark:border-red-500/40 text-[11px] text-red-700 dark:text-red-200"
            >
              {settingsError}
            </div>
          )}
          <div className="grid grid-cols-2 gap-2 text-xs font-mono text-slate-700 dark:text-slate-200">
            <div className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
              ONNX 置信度线:{" "}
              <span className="font-bold">
                {ymsSettings?.vision_vlm_confidence_threshold != null
                  ? Number(ymsSettings.vision_vlm_confidence_threshold).toFixed(2)
                  : "--"}
              </span>
            </div>
            <div className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
              Top1-Top2 差值:{" "}
              <span className="font-bold">
                {ymsSettings?.vision_vlm_margin_threshold != null
                  ? Number(ymsSettings.vision_vlm_margin_threshold).toFixed(2)
                  : "--"}
              </span>
            </div>
            <div className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
              0-Token 快路径:{" "}
              <span className="font-bold">
                {ymsSettings?.normal_yield_fast_pass_threshold != null
                  ? `≥ ${
                      Number.isInteger(Number(ymsSettings.normal_yield_fast_pass_threshold))
                        ? Number(ymsSettings.normal_yield_fast_pass_threshold)
                        : Number(ymsSettings.normal_yield_fast_pass_threshold).toFixed(1)
                    }%`
                  : "--"}
              </span>
            </div>
            <div className="p-2 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
              BH-FDR 显著:{" "}
              <span className="font-bold">
                {ymsSettings?.bh_fdr_alpha != null ? `q < ${ymsSettings.bh_fdr_alpha}` : "--"}
              </span>
            </div>
          </div>
          <p className="text-[11px] text-slate-600 dark:text-slate-400">
            低于置信度阈值或复合缺陷时自动升级调用{" "}
            <span className="font-mono">{ymsSettings?.vlm_model || "VLM"}</span>{" "}
            复核（{ymsSettings ? (ymsSettings.vlm_configured ? "已启用" : "离线降级") : "待同步"}）；正常高良率片走 0-Token 本地快路径。
            {ymsSettings && (
              <span className="block mt-1 font-mono text-[10px] text-slate-600 dark:text-slate-400">
                日限额：LLM {ymsSettings.max_daily_llm_calls} / VLM {ymsSettings.max_daily_vlm_calls} · 推理上限 {ymsSettings.max_agent_steps} 步
              </span>
            )}
          </p>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-sm space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-bold text-slate-800 dark:text-slate-100 flex items-center gap-1.5">
              <Clock className="w-4 h-4 text-sky-500" />
              HITL 归因复核队列与质量闭环
            </h3>
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                aria-expanded={replayOpen}
                onClick={toggleReplayPanel}
                disabled={replayLoading}
                className={`px-2 py-0.5 rounded-lg border text-[11px] font-medium flex items-center gap-1 transition disabled:opacity-50 disabled:cursor-not-allowed ${
                  replayOpen
                    ? "bg-indigo-600 border-indigo-600 text-white"
                    : "border-indigo-300 dark:border-indigo-500/40 bg-indigo-50 dark:bg-indigo-950/30 text-indigo-700 dark:text-indigo-300 hover:bg-indigo-100 dark:hover:bg-indigo-900/40"
                }`}
                title="离线回放已驳回 Bad Case，验证 ONNX 真值复测匹配率与 PITFALL 避坑注入率"
              >
                <FlaskConical className="w-3 h-3" />
                {replayOpen ? "收起回放" : "Bad Case 回放预览"}
              </button>
              {(auditSummary?.rejected_count || 0) > 0 ? (
                <a
                  href="/api/yms/analyses/bad-cases.jsonl"
                  target="_blank"
                  rel="noreferrer"
                  className="px-2 py-0.5 rounded-lg border border-red-300 dark:border-red-500/40 bg-red-50 dark:bg-red-950/30 text-red-700 dark:text-red-300 text-[11px] font-medium flex items-center gap-1 hover:bg-red-100 dark:hover:bg-red-900/40"
                  title="导出全部人工驳回的 Bad Case JSONL，用于模型与 Prompt 迭代"
                >
                  <Download className="w-3 h-3" />
                  导出 Bad Case ({auditSummary.rejected_count})
                </a>
              ) : (
                <span
                  className="px-2 py-0.5 rounded-lg border border-slate-200 dark:border-slate-700 text-[11px] text-slate-600 dark:text-slate-400 flex items-center gap-1"
                  title="驳回误判样本后可在此一键导出 JSONL 标注集"
                >
                  <Download className="w-3 h-3" />
                  Bad Case (0)
                </span>
              )}
            </div>
          </div>

          {auditSummary && (
            <div className="space-y-2">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5 text-center">
                <div className="p-2 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                  <div className="text-[10px] text-slate-600 dark:text-slate-400">累计归因</div>
                  <div className="text-sm font-bold text-slate-800 dark:text-slate-100 font-mono">
                    {auditSummary.total_analyses}
                  </div>
                </div>
                <div className="p-2 rounded-lg bg-amber-50/70 dark:bg-amber-950/20 border border-amber-200 dark:border-amber-500/30">
                  <div className="text-[10px] text-amber-700 dark:text-amber-300">待复核</div>
                  <div className="text-sm font-bold text-amber-700 dark:text-amber-300 font-mono">
                    {auditSummary.pending_count}
                  </div>
                </div>
                <div className="p-2 rounded-lg bg-emerald-50/70 dark:bg-emerald-950/20 border border-emerald-200 dark:border-emerald-500/30">
                  <div className="text-[10px] text-emerald-700 dark:text-emerald-300">采纳率</div>
                  <div className="text-sm font-bold text-emerald-700 dark:text-emerald-300 font-mono">
                    {auditSummary.acceptance_rate_pct != null ? `${auditSummary.acceptance_rate_pct}%` : "--"}
                  </div>
                </div>
                <div className="p-2 rounded-lg bg-sky-50/70 dark:bg-sky-950/20 border border-sky-200 dark:border-sky-500/30">
                  <div className="text-[10px] text-sky-700 dark:text-sky-300">0-Token放行</div>
                  <div className="text-sm font-bold text-sky-700 dark:text-sky-300 font-mono">
                    {auditSummary.fast_pass_rate_pct}%
                  </div>
                </div>
              </div>

              {(auditSummary.rejection_breakdown || []).length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 text-[11px] bg-red-50/60 dark:bg-red-950/20 border border-red-200 dark:border-red-500/30 rounded-lg px-2.5 py-1.5">
                  <span className="text-red-700 dark:text-red-300 font-semibold">驳回分布：</span>
                  {auditSummary.rejection_breakdown.map((item) => (
                    <span
                      key={item.reason}
                      className="px-1.5 py-0.5 rounded bg-white dark:bg-slate-900 border border-red-200 dark:border-red-800 text-red-700 dark:text-red-300 font-mono text-[10px]"
                    >
                      {item.reason} ×{item.count}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {replayOpen && (
            <div className="p-3 rounded-xl border border-indigo-200 dark:border-indigo-500/30 bg-indigo-50/40 dark:bg-indigo-950/20 space-y-2.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="font-bold text-indigo-800 dark:text-indigo-200 flex items-center gap-1.5">
                  <FlaskConical className="w-3.5 h-3.5 text-indigo-600 dark:text-indigo-400" />
                  Bad Case 离线回放预览（ONNX 真值复测 · PITFALL 避坑注入）
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={loadBadCaseReplay}
                    disabled={replayLoading}
                    className="px-2 py-0.5 rounded border border-indigo-300 dark:border-indigo-700 bg-white dark:bg-slate-900 text-[11px] text-indigo-700 dark:text-indigo-300 flex items-center gap-1 hover:bg-indigo-50 dark:hover:bg-slate-800 disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    <RefreshCw className={`w-3 h-3 ${replayLoading ? "animate-spin" : ""}`} />
                    {replayLoading ? "回放中..." : "重跑回放"}
                  </button>
                  <button
                    type="button"
                    onClick={() => setReplayOpen(false)}
                    aria-label="关闭回放面板"
                    className="p-0.5 rounded text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-800"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              {replayError && (
                <div
                  role="alert"
                  aria-live="assertive"
                  className="p-2 rounded-lg bg-red-50 dark:bg-red-950/40 border border-red-300 dark:border-red-500/40 text-[11px] text-red-700 dark:text-red-200"
                >
                  {replayError}
                </div>
              )}

              {replayLoading && !replayData && (
                <div role="status" aria-live="polite" className="py-4 text-center text-[11px] text-indigo-600 dark:text-indigo-300">
                  正在对历史驳回样本执行确定性 ONNX 与 PITFALL RAG 回放...
                </div>
              )}

              {replayData && replayData.total_bad_cases === 0 && (
                <div className="p-3 rounded-lg border border-dashed border-indigo-300 dark:border-indigo-700 text-center text-[11px] text-slate-600 dark:text-slate-400">
                  当前暂无已驳回的 Bad Case，驳回误判记录后即可在此预览 ONNX 真值复测匹配率与 PITFALL 避坑注入效果。
                </div>
              )}

              {replayData && replayData.total_bad_cases > 0 && (
                <div className="space-y-2.5">
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5 text-center">
                    <div className="p-2 rounded-lg bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
                      <div className="text-[10px] text-slate-600 dark:text-slate-400">回放样本</div>
                      <div className="text-sm font-bold font-mono text-slate-800 dark:text-slate-100">
                        {replayData.total_bad_cases}
                      </div>
                      <div className="text-[10px] text-slate-600 dark:text-slate-400">
                        DuckDB {replayData.replayed_with_duckdb} · 跳过 {replayData.skipped_missing_wafer}
                      </div>
                    </div>
                    <div className="p-2 rounded-lg bg-white dark:bg-slate-900 border border-emerald-200 dark:border-emerald-500/30">
                      <div className="text-[10px] text-emerald-700 dark:text-emerald-300">ONNX 真值匹配率</div>
                      <div className="text-sm font-bold font-mono text-emerald-700 dark:text-emerald-300">
                        {replayData.onnx_truth_match_rate != null
                          ? `${(replayData.onnx_truth_match_rate * 100).toFixed(1)}%`
                          : "--"}
                      </div>
                      <div className="text-[10px] text-slate-600 dark:text-slate-400">
                        命中 {replayData.onnx_truth_match_count}/{replayData.truth_evaluated_count} · 纠偏 {replayData.pattern_changed_count}
                      </div>
                    </div>
                    <div className="p-2 rounded-lg bg-white dark:bg-slate-900 border border-amber-200 dark:border-amber-500/30">
                      <div className="text-[10px] text-amber-700 dark:text-amber-300">PITFALL 避坑注入率</div>
                      <div className="text-sm font-bold font-mono text-amber-700 dark:text-amber-300">
                        {replayData.pitfall_injection_rate != null
                          ? `${(replayData.pitfall_injection_rate * 100).toFixed(1)}%`
                          : "--"}
                      </div>
                      <div className="text-[10px] text-slate-600 dark:text-slate-400">
                        生效 {replayData.pitfall_injected_count}/{replayData.total_bad_cases}
                      </div>
                    </div>
                  </div>

                  {(replayData.rejection_breakdown || []).length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                      <span className="font-semibold text-slate-600 dark:text-slate-300">驳回原因分布：</span>
                      {replayData.rejection_breakdown.map((b) => {
                        const pct = Math.round((b.count / Math.max(1, replayData.total_bad_cases)) * 100);
                        return (
                          <span
                            key={b.reason}
                            className="px-1.5 py-0.5 rounded bg-white dark:bg-slate-900 border border-red-200 dark:border-red-800/70 text-red-700 dark:text-red-300 font-mono"
                          >
                            {b.reason} ×{b.count} ({pct}%)
                          </span>
                        );
                      })}
                    </div>
                  )}

                  <div className="space-y-1.5 max-h-[260px] overflow-y-auto pr-0.5">
                    {(replayData.items || []).map((item) => (
                      <div
                        key={item.analysis_id}
                        className="p-2 rounded-lg bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-1 text-[11px]"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-1.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-mono font-bold text-slate-800 dark:text-slate-100">
                              {item.wafer_id}
                            </span>
                            <span className="px-1.5 py-0.5 rounded bg-red-100 text-red-700 dark:bg-red-500/20 dark:text-red-300 text-[10px]">
                              {item.rejection_reason}
                            </span>
                            {item.pattern_changed && (
                              <span className="px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-700 dark:bg-indigo-500/20 dark:text-indigo-300 text-[10px] font-semibold">
                                模式纠偏
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-1">
                            {item.onnx_matches_truth === true && (
                              <span className="px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-300 text-[10px] font-semibold">
                                ONNX 匹配真值
                              </span>
                            )}
                            {item.onnx_matches_truth === false && (
                              <span className="px-1.5 py-0.5 rounded bg-red-100 text-red-700 dark:bg-red-500/20 dark:text-red-300 text-[10px] font-semibold">
                                ONNX 未中真值
                              </span>
                            )}
                            {item.onnx_matches_truth == null && (
                              <span className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-400 text-[10px]">
                                无 DuckDB 真值
                              </span>
                            )}
                          </div>
                        </div>

                        <div className="flex flex-wrap items-center gap-2 text-[10px] text-slate-600 dark:text-slate-300 font-mono">
                          <span>
                            原判: {item.original_pattern || "--"}
                            {item.replay_pattern ? ` → 回放: ${item.replay_pattern}` : ""}
                            {item.replay_confidence != null ? ` (${(item.replay_confidence * 100).toFixed(1)}%)` : ""}
                          </span>
                          {item.true_pattern && <span>真值: {item.true_pattern}</span>}
                        </div>

                        <div className="flex flex-wrap items-center justify-between gap-1.5 text-[10px]">
                          <div className="flex flex-wrap items-center gap-1">
                            {item.replay_top_suspect && (
                              <span className="px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 font-mono">
                                复核嫌疑: {item.replay_top_suspect.tool_id} {item.replay_top_suspect.chamber_id}
                                {item.replay_top_suspect.p_value_fdr != null
                                  ? ` (q=${Number(item.replay_top_suspect.p_value_fdr).toExponential(1)})`
                                  : ""}
                              </span>
                            )}
                            {item.composite_unmasked && (
                              <span className="px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 dark:bg-amber-500/20 dark:text-amber-300 font-semibold">
                                复合双腔室 ({(item.replay_significant_suspects || []).length})
                              </span>
                            )}
                            {(item.pitfall_evidence_ids || []).map((pid) => (
                              <span
                                key={pid}
                                className="px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 dark:bg-amber-500/20 dark:text-amber-300 font-mono font-semibold"
                              >
                                {pid}
                              </span>
                            ))}
                            {!item.pitfall_injected && (
                              <span className="text-slate-600 dark:text-slate-400">未命中 PITFALL 避坑</span>
                            )}
                          </div>
                          {onOpenAnalysisInWorkbench && (
                            <button
                              type="button"
                              disabled={Boolean(openingAnalysisId)}
                              onClick={() => handleOpenInWorkbench(item.analysis_id)}
                              className="text-indigo-600 dark:text-indigo-400 hover:underline font-medium flex items-center gap-0.5 disabled:opacity-50 disabled:cursor-not-allowed"
                            >
                              <ArrowUpRight className="w-3 h-3" />
                              {openingAnalysisId === item.analysis_id ? "加载中..." : "工作台回看"}
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-1">
            {filterTabs.map((tab) => (
              <button
                type="button"
                key={tab.id}
                aria-pressed={auditFilter === tab.id}
                onClick={() => handleAuditFilterChange(tab.id)}
                className={`px-2 py-0.5 rounded-lg text-[11px] font-medium transition ${
                  auditFilter === tab.id
                    ? "bg-indigo-600 text-white"
                    : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700"
                }`}
              >
                {tab.label}
                {tab.count != null ? ` (${tab.count})` : ""}
              </button>
            ))}
          </div>

          {auditActionMsg.text && (
            <div
              role={auditActionMsg.isError ? "alert" : "status"}
              aria-live={auditActionMsg.isError ? "assertive" : "polite"}
              className={`p-2.5 rounded-lg border text-xs ${
                auditActionMsg.isError
                  ? "bg-red-50 dark:bg-red-950/40 border-red-300 dark:border-red-500/40 text-red-700 dark:text-red-200"
                  : auditActionMsg.isRejected
                  ? "bg-amber-50 dark:bg-amber-950/30 border-amber-200 dark:border-amber-500/30 text-amber-800 dark:text-amber-200"
                  : "bg-emerald-50 dark:bg-emerald-950/40 border-emerald-200 dark:border-emerald-500/30 text-emerald-800 dark:text-emerald-200"
              }`}
            >
              {auditActionMsg.text}
            </div>
          )}

          {displayedAnalyses.length === 0 ? (
            <p className="text-xs text-slate-600 dark:text-slate-400 text-center py-4 border border-dashed border-slate-200 dark:border-slate-800 rounded-lg">
              {auditLoading ? "加载中..." : "当前筛选条件下暂无归因审计记录。"}
            </p>
          ) : (
            <div className="space-y-1.5 text-xs max-h-[460px] overflow-y-auto pr-0.5">
              {displayedAnalyses.map((a) => {
                const isExpanded = expandedAnalysisId === a.analysis_id;
                const isHighlighted = highlightAnalysisId === a.analysis_id;
                const stMeta = AUDIT_STATUS_META[a.status] || AUDIT_STATUS_META.pending_review;
                const isBusy = auditBusyId === a.analysis_id;
                const isHistoryPinned = isPinnedExtra && pinnedAnalysis?.analysis_id === a.analysis_id;
                const linkedCaseStatus = resolveLinkedCaseStatus(a.linked_case_id, allCases);
                const isLinkedCaseRevoked = linkedCaseStatus === "revoked";
                return (
                  <div
                    key={a.analysis_id}
                    ref={(el) => {
                      if (el) analysisCardRefs.current[a.analysis_id] = el;
                      else delete analysisCardRefs.current[a.analysis_id];
                    }}
                    className={`rounded-lg border transition ${
                      isHighlighted
                        ? "ring-2 ring-indigo-500/50 border-indigo-400 dark:border-indigo-500 bg-indigo-50/40 dark:bg-indigo-950/20"
                        : "bg-slate-50 dark:bg-slate-950 border-slate-200 dark:border-slate-800"
                    }`}
                  >
                    <button
                      type="button"
                      aria-expanded={isExpanded}
                      onClick={() => setExpandedAnalysisId(isExpanded ? null : a.analysis_id)}
                      className="w-full p-2 flex flex-wrap sm:flex-nowrap items-start sm:items-center justify-between gap-x-2 gap-y-1.5 text-left hover:bg-slate-100/70 dark:hover:bg-slate-900/60 rounded-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                    >
                      <div className="min-w-0 flex-1 flex items-center gap-1.5">
                        {isExpanded ? (
                          <ChevronDown className="w-3.5 h-3.5 text-slate-600 dark:text-slate-400 shrink-0" />
                        ) : (
                          <ChevronRight className="w-3.5 h-3.5 text-slate-600 dark:text-slate-400 shrink-0" />
                        )}
                        <div className="min-w-0 flex flex-wrap items-baseline gap-x-1.5 gap-y-0.5">
                          <span className="font-mono font-semibold text-slate-800 dark:text-slate-200 break-all">{a.wafer_id}</span>
                          <span className="text-slate-600 dark:text-slate-400">{a.final_pattern}</span>
                          <span className="font-mono text-[10px] text-slate-600 dark:text-slate-400">
                            {formatLocalTime(a.created_at)}
                          </span>
                        </div>
                      </div>
                      <div className="flex flex-wrap items-center gap-1 pl-5 sm:pl-0 sm:shrink-0">
                        {isHistoryPinned && (
                          <span className="px-1.5 py-0.5 rounded bg-purple-100 text-purple-700 dark:bg-purple-500/20 dark:text-purple-300 text-[10px] font-medium">
                            历史定位
                          </span>
                        )}
                        {a.linked_case_id && (
                          <span
                            className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-medium ${
                              isLinkedCaseRevoked
                                ? "bg-amber-100 text-amber-800 dark:bg-amber-500/20 dark:text-amber-300"
                                : "bg-indigo-100 text-indigo-700 dark:bg-indigo-500/20 dark:text-indigo-300"
                            }`}
                          >
                            → {a.linked_case_id}
                            {isLinkedCaseRevoked ? " (已作废)" : ""}
                          </span>
                        )}
                        <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${stMeta.cls}`}>
                          {stMeta.label}
                        </span>
                      </div>
                    </button>

                    {isExpanded && (
                      <div className="px-3 pb-3 pt-2 border-t border-slate-200 dark:border-slate-800 space-y-2 text-[11px]">
                        {a.executive_summary && (
                          <p className="text-slate-700 dark:text-slate-300 leading-relaxed">
                            {a.executive_summary}
                          </p>
                        )}

                        <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                          {a.root_tool && (
                            <span className="px-1.5 py-0.5 rounded bg-amber-100/80 text-amber-800 dark:bg-amber-500/20 dark:text-amber-300 font-mono font-semibold">
                              嫌疑机台：{a.root_step} / {a.root_tool} {a.root_chamber}
                            </span>
                          )}
                          {a.yield_pct != null && (
                            <span className="px-1.5 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800 text-slate-700 dark:text-slate-300 font-mono">
                              良率 {Number(a.yield_pct).toFixed(2)}%
                            </span>
                          )}
                          {(a.cited_evidence_ids || []).map((eid) => (
                            <span
                              key={eid}
                              className="px-1.5 py-0.5 rounded bg-indigo-100/80 dark:bg-indigo-500/20 text-indigo-700 dark:text-indigo-300 font-mono"
                            >
                              {eid}
                            </span>
                          ))}
                        </div>

                        {(a.d5_actions || []).length > 0 && (
                          <div className="text-slate-600 dark:text-slate-400">
                            <span className="font-semibold text-slate-700 dark:text-slate-200">D5 建议：</span>
                            {a.d5_actions[0]}
                          </div>
                        )}

                        {a.status === "rejected" && a.rejection_reason && (
                          <div className="text-red-700 dark:text-red-300 flex items-center gap-1">
                            <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                            驳回标注：{a.rejection_reason}
                          </div>
                        )}

                        {a.linked_case_id && (
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="text-slate-600 dark:text-slate-400">
                              {isLinkedCaseRevoked ? "关联案例（已作废）：" : "已沉淀案例："}
                            </span>
                            <button
                              type="button"
                              onClick={() => locateCase(a.linked_case_id)}
                              className={`font-mono font-semibold hover:underline flex items-center gap-0.5 ${
                                isLinkedCaseRevoked
                                  ? "text-amber-700 dark:text-amber-300"
                                  : "text-indigo-600 dark:text-indigo-400"
                              }`}
                            >
                              <Link2 className="w-3 h-3" />
                              {isLinkedCaseRevoked
                                ? `在左侧已作废栏查看 ${a.linked_case_id}`
                                : `在左侧定位 ${a.linked_case_id}`}
                            </button>
                          </div>
                        )}

                        <div className="flex flex-wrap items-center gap-1.5 pt-1">
                          {a.status !== "fast_pass" && a.status !== "confirmed" && (
                            <button
                              type="button"
                              onClick={() => handleInlineReview(a.analysis_id, "confirmed")}
                              disabled={Boolean(auditBusyId)}
                              className="px-2.5 py-1 rounded-md bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 disabled:cursor-not-allowed text-white font-semibold flex items-center gap-1"
                            >
                              <CheckCircle2 className="w-3 h-3" />
                              {isBusy ? "处理中..." : "确认并沉淀案例"}
                            </button>
                          )}
                          {a.status !== "fast_pass" && a.status !== "rejected" && (
                            <button
                              ref={(el) => {
                                if (el) rejectTriggerRefs.current[a.analysis_id] = el;
                                else delete rejectTriggerRefs.current[a.analysis_id];
                              }}
                              type="button"
                              aria-expanded={rejectTargetId === a.analysis_id}
                              aria-controls={`yms-reject-panel-${a.analysis_id}`}
                              onClick={() => {
                                if (rejectTargetId === a.analysis_id) {
                                  closeRejectPopover(a.analysis_id, false);
                                } else {
                                  setRejectTargetId(a.analysis_id);
                                  setRejectReason(REJECT_REASONS[0]);
                                }
                              }}
                              disabled={Boolean(auditBusyId)}
                              className="px-2 py-1 rounded-md bg-white dark:bg-slate-800 hover:bg-red-50 dark:hover:bg-red-900/40 disabled:opacity-50 disabled:cursor-not-allowed border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 flex items-center gap-1"
                            >
                              <XCircle className="w-3 h-3" />
                              驳回
                            </button>
                          )}
                          <a
                            href={`/api/yms/analyses/${encodeURIComponent(a.analysis_id)}/report.md`}
                            target="_blank"
                            rel="noreferrer"
                            className="px-2 py-1 rounded-md bg-white dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 flex items-center gap-1"
                          >
                            <Download className="w-3 h-3" />
                            导出 8D
                          </a>
                          {onOpenAnalysisInWorkbench && (
                            <button
                              type="button"
                              disabled={Boolean(openingAnalysisId)}
                              onClick={() => handleOpenInWorkbench(a.analysis_id)}
                              className="px-2 py-1 rounded-md bg-indigo-50 dark:bg-indigo-500/15 hover:bg-indigo-100 dark:hover:bg-indigo-500/25 border border-indigo-200 dark:border-indigo-500/40 text-indigo-700 dark:text-indigo-300 font-medium flex items-center gap-1 disabled:opacity-50 disabled:cursor-not-allowed"
                            >
                              <ArrowUpRight className="w-3 h-3" />
                              {openingAnalysisId === a.analysis_id ? "加载中..." : "工作台回看"}
                            </button>
                          )}
                        </div>

                        {rejectTargetId === a.analysis_id && (
                          <div
                            id={`yms-reject-panel-${a.analysis_id}`}
                            role="region"
                            aria-label={`驳回记录 ${a.analysis_id} 确认`}
                            onKeyDown={(e) => {
                              if (e.key === "Escape" && !e.nativeEvent?.isComposing) {
                                e.preventDefault();
                                e.stopPropagation();
                                closeRejectPopover(a.analysis_id, true);
                              }
                            }}
                            className="pt-2 border-t border-red-200 dark:border-red-900/50 flex flex-wrap items-center gap-1.5"
                          >
                            <select
                              ref={rejectSelectRef}
                              id={`yms-inline-reject-${a.analysis_id}`}
                              name={`yms-inline-reject-${a.analysis_id}`}
                              aria-label="选择驳回原因"
                              value={rejectReason}
                              onChange={(e) => setRejectReason(e.target.value)}
                              className="w-full sm:w-auto max-w-full bg-white dark:bg-slate-900 border border-red-300 dark:border-red-700 rounded px-2 py-1 text-[11px] text-slate-900 dark:text-slate-100 focus:outline-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                            >
                              {REJECT_REASONS.map((r) => (
                                <option key={r} value={r}>
                                  {r}
                                </option>
                              ))}
                            </select>
                            <button
                              type="button"
                              onClick={() => handleInlineReview(a.analysis_id, "rejected")}
                              disabled={Boolean(auditBusyId)}
                              className="px-2.5 py-1 rounded bg-red-600 hover:bg-red-500 text-white font-semibold disabled:opacity-50 disabled:cursor-not-allowed"
                            >
                              提交驳回
                            </button>
                            <button
                              type="button"
                              onClick={() => closeRejectPopover(a.analysis_id, true)}
                              className="px-2 py-1 rounded text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-800"
                            >
                              取消
                            </button>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
