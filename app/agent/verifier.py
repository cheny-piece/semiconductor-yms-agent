from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError


class RootCauseHypothesis(BaseModel):
    step_id: str
    tool_id: str
    chamber_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence_ids: list[str] = Field(default_factory=list)


class EightDDraft(BaseModel):
    d2_problem: str
    d3_containment: list[str]
    d4_root_cause: str
    d5_corrective_actions: list[str]
    d6_verification: list[str]


class YieldReportSchema(BaseModel):
    defect_pattern: str
    is_composite: bool = False
    severity: Literal["normal", "medium", "high", "critical"]
    executive_summary: str
    root_cause_hypotheses: list[RootCauseHypothesis] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    eight_d_draft: EightDDraft


def verify_report(
    raw_obj: dict[str, Any] | None,
    valid_evidence_ids: set[str],
    require_evidence: bool = True,
) -> tuple[YieldReportSchema | None, list[str]]:
    """Deterministically validate LLM output schema and grounding evidence IDs."""
    errors: list[str] = []
    if not isinstance(raw_obj, dict):
        return None, ["Output is not a valid JSON object."]

    try:
        parsed = YieldReportSchema.model_validate(raw_obj)
    except ValidationError as exc:
        return None, [f"Schema validation error: {err['loc']} - {err['msg']}" for err in exc.errors()]

    all_cited = set(parsed.cited_evidence_ids)
    for hyp in parsed.root_cause_hypotheses:
        all_cited.update(hyp.evidence_ids)

    invalid_ids = sorted(eid for eid in all_cited if eid not in valid_evidence_ids)
    if invalid_ids:
        errors.append(
            f"Fabricated or unknown evidence_ids: {invalid_ids}. Valid IDs are: {sorted(valid_evidence_ids)}"
        )

    if require_evidence and valid_evidence_ids and not all_cited:
        errors.append(
            f"Report cited zero evidence_ids. Must cite at least one valid evidence_id from: {sorted(valid_evidence_ids)}"
        )

    if errors:
        return None, errors
    return parsed, []


def build_deterministic_fallback_report(
    wafer_id: str,
    lot_id: str,
    final_pattern: str,
    is_composite: bool,
    yield_pct: float,
    commonality: dict[str, Any],
    kb_docs: list[dict[str, Any]],
    vlm_result: dict[str, Any] | None,
    fallback_reason: str,
) -> dict[str, Any]:
    """Safe deterministic fallback report when LLM is unavailable or verification fails."""
    suspects = commonality.get("suspects") or []
    sig_suspects = [s for s in suspects if s.get("is_significant")] or suspects[:2]

    hyps: list[dict[str, Any]] = []
    cited: list[str] = ["ONNX-01"]
    if vlm_result:
        cited.append(str(vlm_result.get("evidence_id", "VLM-01")))

    for s in sig_suspects[:2]:
        eid = str(s.get("evidence_id", "STAT-01"))
        if eid not in cited:
            cited.append(eid)
        hyps.append(
            {
                "step_id": s["step_id"],
                "tool_id": s["tool_id"],
                "chamber_id": s["chamber_id"],
                "confidence": 0.9 if s.get("is_significant") else 0.6,
                "rationale": (
                    f"Fisher精确检验 p={s['p_value']}, OddsRatio={s['odds_ratio']}, "
                    f"异常覆盖率 {s['abnormal_coverage']*100:.1f}%, 腔室良率差 {s['yield_delta_pct']}%"
                ),
                "evidence_ids": [eid],
            }
        )

    actions: list[str] = []
    mech_parts: list[str] = []
    for doc in kb_docs[:2]:
        eid = doc["evidence_id"]
        if eid not in cited:
            cited.append(eid)
        mech_parts.append(doc["mechanism"])
        actions.extend(doc.get("recommended_actions") or [])

    if not actions:
        actions = [
            "对 Top-1 嫌疑腔室执行停机点检与工艺参数核对",
            "复测同批次对照晶圆并核查近期 PM 日志",
        ]

    severity: Literal["normal", "medium", "high", "critical"]
    if final_pattern == "none" and yield_pct >= 96.0:
        severity = "normal"
    elif yield_pct < 75.0 or is_composite:
        severity = "critical"
    elif yield_pct < 90.0:
        severity = "high"
    else:
        severity = "medium"

    top_str = (
        f"{hyps[0]['step_id']} / {hyps[0]['tool_id']} / {hyps[0]['chamber_id']}"
        if hyps
        else "未检测到单一显著腔室"
    )
    summary = (
        f"[确定性规则报告 · {fallback_reason}] 晶圆 {wafer_id}（批次 {lot_id}）良率 {yield_pct:.2f}%，"
        f"缺陷模式判定为 {final_pattern}{'（复合缺陷）' if is_composite else ''}；"
        f"统计学共性归因指向首要嫌疑机台 {top_str}。"
    )

    return {
        "defect_pattern": final_pattern,
        "is_composite": is_composite,
        "severity": severity,
        "executive_summary": summary,
        "root_cause_hypotheses": hyps,
        "cited_evidence_ids": cited,
        "eight_d_draft": {
            "d2_problem": f"批次 {lot_id} 晶圆 {wafer_id} 出现 {final_pattern} 缺陷，实测良率 {yield_pct:.2f}%。",
            "d3_containment": [
                f"临时 Hold 经过 {top_str} 的在制高风险批次",
                "隔离同批次异常晶圆待 PIE/YE 复核",
            ],
            "d4_root_cause": " ".join(mech_parts) or f"共性统计指向 {top_str}，需结合机台 PM 与 FDC 波形进一步确认。",
            "d5_corrective_actions": actions[:4],
            "d6_verification": [
                "完成机台维护后连续追踪 2 批控片（Monitor Wafer）良率恢复至 >= 96%",
                "确认 Wafer Map 空间缺陷模式完全消失",
            ],
        },
        "generation_mode": f"deterministic_fallback:{fallback_reason}",
    }


def render_8d_markdown(analysis: dict[str, Any]) -> str:
    """Render a persisted analysis record into a clean Markdown 8D Yield Analysis Report."""
    rep = analysis["report"]
    d8 = rep.get("eight_d_draft") or {}
    hyps = rep.get("root_cause_hypotheses") or []

    lines = [
        f"# 8D 晶圆良率异常分析报告（{analysis['analysis_id']}）",
        "",
        f"- **晶圆 ID**: `{analysis['wafer_id']}`",
        f"- **批次 ID**: `{analysis['lot_id']}`",
        f"- **缺陷模式**: `{rep.get('defect_pattern', analysis['final_pattern'])}`{' (复合缺陷)' if rep.get('is_composite') else ''}",
        f"- **实测良率**: `{analysis['yield_pct']}%`",
        f"- **视觉路由**: `{analysis['vision_route']}`",
        f"- **复核状态**: `{analysis['status']}`",
        f"- **生成时间**: `{analysis['created_at']}`",
        "",
        "## D1 / 执行摘要",
        rep.get("executive_summary", ""),
        "",
        "## D2 / 问题描述",
        d8.get("d2_problem", ""),
        "",
        "## D3 / 临时围堵措施（Containment）",
    ]
    for item in d8.get("d3_containment") or []:
        lines.append(f"- {item}")

    lines.extend(["", "## D4 / 根因分析与嫌疑机台矩阵", d8.get("d4_root_cause", ""), ""])
    if hyps:
        lines.append("| 工序 | 机台 | 腔室 | 置信度 | 证据 ID | 归因说明 |")
        lines.append("|---|---|---|---:|---|---|")
        for h in hyps:
            eids = ", ".join(h.get("evidence_ids") or [])
            lines.append(
                f"| {h['step_id']} | {h['tool_id']} | {h['chamber_id']} | {h['confidence']:.2f} | `{eids}` | {h['rationale']} |"
            )

    lines.extend(["", "## D5 / 永久纠正措施（Corrective Actions）"])
    for item in d8.get("d5_corrective_actions") or []:
        lines.append(f"- {item}")

    lines.extend(["", "## D6 / 效果验证计划（Verification）"])
    for item in d8.get("d6_verification") or []:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            f"## 引用证据链",
            ", ".join(f"`{eid}`" for eid in (rep.get("cited_evidence_ids") or [])),
        ]
    )
    return "\n".join(lines) + "\n"
