from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.utils import is_custom_upload_lot, normalize_lot_id

CANONICAL_DEFECT_CLASSES: tuple[str, ...] = (
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
    "none",
)

_DEFECT_CLASS_CANONICAL_MAP: dict[str, str] = {}
for _cls in CANONICAL_DEFECT_CLASSES:
    _low = _cls.lower()
    _DEFECT_CLASS_CANONICAL_MAP[_low] = _cls
    _DEFECT_CLASS_CANONICAL_MAP[_low.replace("-", "")] = _cls
    _DEFECT_CLASS_CANONICAL_MAP[_low.replace("-", "_")] = _cls
    _DEFECT_CLASS_CANONICAL_MAP[_low.replace("-", " ")] = _cls

_FORBIDDEN_DEFECT_BRACKET_RE = re.compile(r"[()（）\[\]【】{}<>《》]")
_VALID_DEFECT_SEGMENT_RE = re.compile(r"^[A-Za-z]+(?:[\s_\-]+[A-Za-z]+)*$")


def normalize_defect_pattern(raw: Any) -> tuple[str | None, str | None]:
    """Normalize defect_pattern into canonical English class or 'A+B' composite; reject Chinese/brackets/unknown labels."""
    text = str(raw or "").strip()
    if not text:
        return None, "defect_pattern must be non-empty."
    if _FORBIDDEN_DEFECT_BRACKET_RE.search(text):
        return (
            None,
            f"defect_pattern '{text}' must not contain parenthetical or bracketed annotations; "
            f"use canonical English class(es) only ({'|'.join(CANONICAL_DEFECT_CLASSES)}) "
            "or '+' composite format like 'Edge-Ring+Scratch'.",
        )
    if any(ord(ch) > 127 for ch in text):
        return (
            None,
            f"defect_pattern '{text}' must use canonical English class names "
            f"({'|'.join(CANONICAL_DEFECT_CLASSES)}) or '+' composite format without Chinese/non-ASCII text.",
        )

    raw_parts = text.split("+")
    canonical_parts: list[str] = []
    for part in raw_parts:
        seg = part.strip()
        if not seg:
            return (
                None,
                f"defect_pattern '{text}' contains an empty composite component around '+'.",
            )
        if not _VALID_DEFECT_SEGMENT_RE.fullmatch(seg):
            return (
                None,
                f"defect_pattern '{text}' contains invalid component '{seg}'; "
                f"use canonical English class(es) ({'|'.join(CANONICAL_DEFECT_CLASSES)}) separated only by '+'.",
            )
        norm_key = re.sub(r"[\s_\-]+", "-", seg.lower())
        canonical = _DEFECT_CLASS_CANONICAL_MAP.get(norm_key) or _DEFECT_CLASS_CANONICAL_MAP.get(
            norm_key.replace("-", "")
        )
        if canonical is None:
            return (
                None,
                f"Unknown defect_pattern component '{seg}'; expected one of: {', '.join(CANONICAL_DEFECT_CLASSES)}.",
            )
        canonical_parts.append(canonical)

    if len(raw_parts) > 1 and "none" in canonical_parts:
        return (
            None,
            f"defect_pattern '{text}' cannot combine 'none' in a composite pattern.",
        )

    deduped = list(dict.fromkeys(canonical_parts))
    return "+".join(deduped), None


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


def _extract_entity_tuple(obj: dict[str, Any]) -> tuple[str, str, str] | None:
    step = str(obj.get("step_id") or obj.get("root_step") or "").strip()
    tool = str(obj.get("tool_id") or obj.get("root_tool") or "").strip()
    chamber = str(obj.get("chamber_id") or obj.get("root_chamber") or "").strip()
    if step and tool and chamber:
        return (step, tool, chamber)
    return None


_NON_CURRENT_ENTITY_SOURCES: frozenset[str] = frozenset(
    {"rejected_pitfall", "verified_case_memory", "yms_process_kb"}
)


def collect_valid_entities(
    commonality: dict[str, Any] | None = None,
    evidence_catalog: dict[str, dict[str, Any]] | None = None,
    routing: list[dict[str, Any]] | None = None,
    lot_id: str | None = None,
) -> set[tuple[str, str, str]]:
    """Collect grounded (step_id, tool_id, chamber_id) tuples strictly scoped to the current wafer/lot.

    Scoping rules:
    1. Standalone CUSTOM_UPLOAD (no MES lot/wafer linkage): always returns empty set(),
       never harvesting cross-lot SQL/tool-history/FDC entities from evidence_catalog.
    2. Regular wafer with known MES routing: ONLY chambers actually visited by this wafer
       are valid attribution targets (blocks attributing a wafer to an unvisited chamber
       from lot-level commonality suspects or cross-chamber SQL/tool-history comparisons).
    3. Lot-scoped analysis without per-wafer routing (e.g., CSV bound to an existing lot_id):
       grounds from lot commonality suspects and ONLY evidence_catalog payloads/rows that
       explicitly carry a matching lot_id (never harvesting un-lotted SQL/tool-history/FDC
       rows that could belong to another lot); if commonality was supplied with no suspects
       (unknown lot / DuckDB unavailable), returns empty set().
    """
    effective_lot_id = normalize_lot_id(
        lot_id if lot_id is not None else ((commonality or {}).get("lot_id") or "")
    )
    if is_custom_upload_lot(effective_lot_id):
        return set()

    visited_entities: set[tuple[str, str, str]] = set()
    for r in routing or []:
        if isinstance(r, dict):
            ent = _extract_entity_tuple(r)
            if ent:
                visited_entities.add(ent)
    if visited_entities:
        return visited_entities

    entities: set[tuple[str, str, str]] = set()
    for s in (commonality or {}).get("suspects") or []:
        if isinstance(s, dict):
            ent = _extract_entity_tuple(s)
            if ent:
                entities.add(ent)

    if commonality is not None and not entities:
        return set()

    for payload in (evidence_catalog or {}).values():
        if not isinstance(payload, dict):
            continue
        # Never treat rejected bad-case wrong attributions or historical KB/case entities as current-wafer grounded tools
        if str(payload.get("source") or "") in _NON_CURRENT_ENTITY_SOURCES:
            continue
        payload_lot = normalize_lot_id(payload.get("lot_id"))
        if effective_lot_id and payload_lot and payload_lot != effective_lot_id:
            continue
        if not effective_lot_id or payload_lot == effective_lot_id:
            ent = _extract_entity_tuple(payload)
            if ent:
                entities.add(ent)
        for row_key in ("rows", "recent_records"):
            items = payload.get(row_key)
            if isinstance(items, list):
                for row in items:
                    if not isinstance(row, dict):
                        continue
                    row_lot = normalize_lot_id(row.get("lot_id"))
                    effective_row_lot = row_lot or payload_lot
                    if effective_lot_id and effective_row_lot != effective_lot_id:
                        continue
                    row_ent = _extract_entity_tuple(row)
                    if row_ent:
                        entities.add(row_ent)
    return entities


def verify_report(
    raw_obj: dict[str, Any] | None,
    valid_evidence_ids: set[str],
    require_evidence: bool = True,
    valid_entities: set[tuple[str, str, str]] | None = None,
) -> tuple[YieldReportSchema | None, list[str]]:
    """Deterministically validate LLM output schema, grounding evidence IDs, and tool/chamber entities."""
    errors: list[str] = []
    if not isinstance(raw_obj, dict):
        return None, ["Output is not a valid JSON object."]

    try:
        parsed = YieldReportSchema.model_validate(raw_obj)
    except ValidationError as exc:
        return None, [f"Schema validation error: {err['loc']} - {err['msg']}" for err in exc.errors()]

    norm_pattern, pattern_err = normalize_defect_pattern(parsed.defect_pattern)
    parsed.executive_summary = parsed.executive_summary.strip()
    parsed.eight_d_draft.d2_problem = parsed.eight_d_draft.d2_problem.strip()
    parsed.eight_d_draft.d4_root_cause = parsed.eight_d_draft.d4_root_cause.strip()
    if pattern_err is not None or norm_pattern is None:
        errors.append(pattern_err or "defect_pattern must be non-empty.")
    else:
        parsed.defect_pattern = norm_pattern
        if "+" in norm_pattern:
            parsed.is_composite = True
        elif norm_pattern == "none":
            parsed.is_composite = False
    if not parsed.executive_summary:
        errors.append("executive_summary must be non-empty.")
    if not parsed.eight_d_draft.d2_problem:
        errors.append("eight_d_draft.d2_problem must be non-empty.")
    if not parsed.eight_d_draft.d4_root_cause:
        errors.append("eight_d_draft.d4_root_cause must be non-empty.")
    for field_name in ("d3_containment", "d5_corrective_actions", "d6_verification"):
        items = getattr(parsed.eight_d_draft, field_name)
        cleaned_items = [str(item).strip() for item in items if str(item).strip()]
        if not cleaned_items:
            errors.append(f"eight_d_draft.{field_name} must contain at least one non-empty item.")
        else:
            setattr(parsed.eight_d_draft, field_name, cleaned_items)

    parsed.cited_evidence_ids = list(
        dict.fromkeys(str(eid).strip() for eid in parsed.cited_evidence_ids if str(eid).strip())
    )
    all_cited = set(parsed.cited_evidence_ids)
    seen_hyp_entities: set[tuple[str, str, str]] = set()
    for idx, hyp in enumerate(parsed.root_cause_hypotheses):
        hyp.step_id = hyp.step_id.strip()
        hyp.tool_id = hyp.tool_id.strip()
        hyp.chamber_id = hyp.chamber_id.strip()
        hyp.rationale = hyp.rationale.strip()
        hyp.evidence_ids = list(
            dict.fromkeys(str(eid).strip() for eid in hyp.evidence_ids if str(eid).strip())
        )
        if not hyp.step_id or not hyp.tool_id or not hyp.chamber_id:
            errors.append(
                f"root_cause_hypotheses[{idx}] must have non-empty step_id, tool_id, and chamber_id."
            )
        else:
            ent_key = (hyp.step_id, hyp.tool_id, hyp.chamber_id)
            if ent_key in seen_hyp_entities:
                errors.append(
                    f"Duplicate root_cause_hypotheses entity at index {idx}: {ent_key}. Merge duplicate chamber hypotheses into a single entry."
                )
            else:
                seen_hyp_entities.add(ent_key)
        if not hyp.rationale:
            errors.append(f"root_cause_hypotheses[{idx}].rationale must be non-empty.")
        all_cited.update(hyp.evidence_ids)

    if parsed.defect_pattern == "none" and parsed.root_cause_hypotheses:
        errors.append(
            "defect_pattern is 'none' (normal wafer) so root_cause_hypotheses must be empty []."
        )

    invalid_ids = sorted(eid for eid in all_cited if eid not in valid_evidence_ids)
    if invalid_ids:
        errors.append(
            f"Fabricated or unknown evidence_ids: {invalid_ids}. Valid IDs are: {sorted(valid_evidence_ids)}"
        )

    if require_evidence and valid_evidence_ids and not all_cited:
        errors.append(
            f"Report cited zero evidence_ids. Must cite at least one valid evidence_id from: {sorted(valid_evidence_ids)}"
        )

    has_positive_evidence = any(not eid.startswith("PITFALL-") for eid in valid_evidence_ids)
    for idx, hyp in enumerate(parsed.root_cause_hypotheses):
        positive_hyp_eids = [eid for eid in hyp.evidence_ids if not eid.startswith("PITFALL-")]
        if require_evidence and has_positive_evidence and not positive_hyp_eids:
            errors.append(
                f"root_cause_hypotheses[{idx}] must cite at least one non-PITFALL positive evidence_id."
            )

    if valid_entities is not None:
        for idx, hyp in enumerate(parsed.root_cause_hypotheses):
            ent = (hyp.step_id.strip(), hyp.tool_id.strip(), hyp.chamber_id.strip())
            if ent not in valid_entities:
                if valid_entities:
                    errors.append(
                        f"Ungrounded entity in root_cause_hypotheses[{idx}]: {ent} not found in current wafer visited routing / grounded lot entities."
                    )
                else:
                    errors.append(
                        f"Ungrounded entity in root_cause_hypotheses[{idx}]: {ent} cannot be attributed because no grounded tool/chamber entities exist for this wafer/lot (set root_cause_hypotheses to [] for standalone uploads)."
                    )

    if errors:
        return None, errors

    # Ensure top-level cited_evidence_ids is always a deduplicated superset of all hypothesis evidence_ids
    merged_cited: list[str] = []
    seen_cited: set[str] = set()
    for eid in parsed.cited_evidence_ids:
        if eid not in seen_cited:
            seen_cited.add(eid)
            merged_cited.append(eid)
    for hyp in parsed.root_cause_hypotheses:
        for eid in hyp.evidence_ids:
            if eid not in seen_cited:
                seen_cited.add(eid)
                merged_cited.append(eid)
    parsed.cited_evidence_ids = merged_cited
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
    wafer_routing: list[dict[str, Any]] | None = None,
    pitfalls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Safe deterministic fallback report when LLM is unavailable or verification fails."""
    norm_final_pattern, _ = normalize_defect_pattern(final_pattern)
    if norm_final_pattern:
        final_pattern = norm_final_pattern
        if "+" in final_pattern:
            is_composite = True
        elif final_pattern == "none":
            is_composite = False
    is_normal_pattern = final_pattern == "none"
    suspects = [s for s in (commonality.get("suspects") or []) if isinstance(s, dict)]
    raw_sig_suspects = [] if is_normal_pattern else [s for s in suspects if s.get("is_significant")]
    visited_entities: set[tuple[str, str, str]] = set()
    for r in wafer_routing or []:
        if isinstance(r, dict):
            ent = _extract_entity_tuple(r)
            if ent:
                visited_entities.add(ent)

    unvisited_sig_note = ""
    if is_normal_pattern:
        selected_suspects = []
    elif visited_entities:
        if raw_sig_suspects:
            visited_sig = [s for s in raw_sig_suspects if _extract_entity_tuple(s) in visited_entities]
            if visited_sig:
                selected_suspects = visited_sig[:2]
            else:
                selected_suspects = []
                lot_sig_desc = "、".join(
                    f"{s.get('step_id')}/{s.get('tool_id')}/{s.get('chamber_id')}"
                    for s in raw_sig_suspects[:2]
                )
                unvisited_sig_note = (
                    f"当前晶圆实际过站路由未经过批次显著嫌疑腔室（{lot_sig_desc}），不强行归因至未过站机台"
                )
        else:
            selected_suspects = []
    else:
        selected_suspects = raw_sig_suspects[:2]

    hyps: list[dict[str, Any]] = []
    cited: list[str] = ["ONNX-01"]
    if vlm_result:
        cited.append(str(vlm_result.get("evidence_id", "VLM-01")))
    if unvisited_sig_note and raw_sig_suspects:
        lot_eid = str(raw_sig_suspects[0].get("evidence_id", "STAT-01"))
        if lot_eid not in cited:
            cited.append(lot_eid)

    for s in selected_suspects:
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
                    f"Fisher精确检验 p={s['p_value']}"
                    + (f" (FDR q={s['p_value_fdr']})" if s.get("p_value_fdr") is not None else "")
                    + f", OddsRatio={s['odds_ratio']}, "
                    f"异常覆盖率 {s['abnormal_coverage']*100:.1f}%, 腔室良率差 {s['yield_delta_pct']}%"
                ),
                "evidence_ids": [eid],
            }
        )

    actions: list[str] = []
    mech_parts: list[str] = []
    positive_kb_docs = (
        []
        if is_normal_pattern
        else [doc for doc in kb_docs if isinstance(doc, dict) and doc.get("source") != "rejected_pitfall"]
    )
    for doc in positive_kb_docs[:2]:
        eid = str(doc.get("evidence_id") or "").strip()
        if eid and eid not in cited:
            cited.append(eid)
        mech = str(doc.get("mechanism") or "").strip()
        if mech:
            mech_parts.append(mech)
        for act in doc.get("recommended_actions") or []:
            act_clean = str(act).strip()
            if act_clean and act_clean not in actions:
                actions.append(act_clean)

    severity: Literal["normal", "medium", "high", "critical"]
    if is_normal_pattern and yield_pct >= 96.0:
        severity = "normal"
    elif yield_pct < 75.0 or is_composite:
        severity = "critical"
    elif yield_pct < 90.0:
        severity = "high"
    else:
        severity = "medium"

    if not actions:
        if is_normal_pattern and severity == "normal":
            actions = [
                "保持当前工艺参数与机台监控基线，无需针对该单片执行停机维护",
            ]
        elif is_normal_pattern:
            actions = [
                "优先核查 WAT 电性参数与 CP 测试机台/探针卡基线，排查非空间性良率偏低原因",
                "对比同批次对照晶圆与近期 SPC 趋势后再评估是否需要机台点检",
            ]
        elif hyps:
            actions = [
                "对 Top-1 嫌疑腔室执行停机点检与工艺参数核对",
                "复测同批次对照晶圆并核查近期 PM 日志",
            ]
        else:
            actions = [
                "结合晶圆空间缺陷分布核查关联工序机台参数与近期 PM 日志",
                "复测同批次对照晶圆并补充 MES 过站路由后再定位嫌疑腔室",
            ]

    significant_hyps = [
        h for h, s in zip(hyps, selected_suspects) if s.get("is_significant")
    ]
    if len(significant_hyps) >= 2:
        top_str = " 与 ".join(
            f"{h['step_id']} / {h['tool_id']} / {h['chamber_id']}" for h in significant_hyps
        )
    elif hyps:
        top_str = f"{hyps[0]['step_id']} / {hyps[0]['tool_id']} / {hyps[0]['chamber_id']}"
    else:
        top_str = ""

    if is_normal_pattern and severity == "normal":
        summary = (
            f"[确定性规则报告 · {fallback_reason}] 晶圆 {wafer_id}（批次 {lot_id}）实测良率 {yield_pct:.2f}%，"
            "缺陷模式判定为 none（正常晶圆），未检出系统性空间缺陷，不输出嫌疑腔室假设。"
        )
        d2_problem = f"批次 {lot_id} 晶圆 {wafer_id} 实测良率 {yield_pct:.2f}%，缺陷模式判定为 none（无明显空间缺陷模式）。"
        d4_root = "视觉判定当前晶圆为正常片（none），未检出系统性空间缺陷模式，不归因至具体工艺腔室。"
        d3_containment = [
            "当前晶圆无明显空间缺陷且良率处于正常范围，无需停机或围堵，按常规流程放行",
            "持续按常规 SPC 抽检频率监控同批次及后续晶圆",
        ]
        d6_verification = [
            "按常规 SPC 抽检频率持续追踪后续批次良率维持 >= 96%",
            "确认后续晶圆 Wafer Map 维持正常无缺陷分布",
        ]
    elif is_normal_pattern:
        summary = (
            f"[确定性规则报告 · {fallback_reason}] 晶圆 {wafer_id}（批次 {lot_id}）实测良率 {yield_pct:.2f}%，"
            "缺陷模式判定为 none（未检出明显空间聚集缺陷），暂不输出嫌疑腔室假设。"
        )
        d2_problem = f"批次 {lot_id} 晶圆 {wafer_id} 实测良率偏低（{yield_pct:.2f}%），视觉模式判定为 none（未呈现典型空间缺陷形态）。"
        d4_root = (
            "视觉判定为 none（未检出系统性空间缺陷模式），不归因至具体工艺腔室；"
            "建议优先排查非空间性电性漂移、WAT 参数偏移或 CP 测试良率基线。"
        )
        d3_containment = [
            "当前晶圆未检出空间缺陷模式，避免误停工艺腔室，优先复核 CP 测试程序与探针卡状态",
            "核对同批次对照晶圆良率分布与 WAT 电性基线",
        ]
        d6_verification = [
            "复测确认 CP 测试结果一致性，并持续追踪后续批次良率恢复至 >= 96%",
            "确认后续晶圆 Wafer Map 维持无空间缺陷分布",
        ]
    elif unvisited_sig_note:
        summary = (
            f"[确定性规则报告 · {fallback_reason}] 晶圆 {wafer_id}（批次 {lot_id}）良率 {yield_pct:.2f}%，"
            f"缺陷模式判定为 {final_pattern}{'（复合缺陷）' if is_composite else ''}；"
            f"{unvisited_sig_note}。"
        )
        d2_problem = f"批次 {lot_id} 晶圆 {wafer_id} 出现 {final_pattern} 缺陷，实测良率 {yield_pct:.2f}%。"
        d4_root = f"{unvisited_sig_note}。" + (f" 参考工艺机理：{' '.join(mech_parts)}" if mech_parts else " 建议核查单片传输与随机颗粒基线。")
        d3_containment = [
            "隔离当前异常晶圆待 PIE/YE 复核，避免误停无关腔室",
            "核对单片过站记录与同批次对照晶圆缺陷分布",
        ]
        d6_verification = [
            "完成机台维护后连续追踪 2 批控片（Monitor Wafer）良率恢复至 >= 96%",
            "确认 Wafer Map 空间缺陷模式完全消失",
        ]
    elif hyps:
        summary = (
            f"[确定性规则报告 · {fallback_reason}] 晶圆 {wafer_id}（批次 {lot_id}）良率 {yield_pct:.2f}%，"
            f"缺陷模式判定为 {final_pattern}{'（复合缺陷）' if is_composite else ''}；"
            f"统计学共性归因指向首要嫌疑机台 {top_str}。"
        )
        d2_problem = f"批次 {lot_id} 晶圆 {wafer_id} 出现 {final_pattern} 缺陷，实测良率 {yield_pct:.2f}%。"
        d4_root = " ".join(mech_parts) or f"共性统计指向 {top_str}，需结合机台 PM 与 FDC 波形进一步确认。"
        d3_containment = [
            f"临时 Hold 经过 {top_str} 的在制高风险批次",
            "隔离同批次异常晶圆待 PIE/YE 复核",
        ]
        d6_verification = [
            "完成机台维护后连续追踪 2 批控片（Monitor Wafer）良率恢复至 >= 96%",
            "确认 Wafer Map 空间缺陷模式完全消失",
        ]
    else:
        no_suspect_note = (
            "独立上传晶圆缺少 MES 过站与批次共性数据，暂无法自动锁定单一嫌疑腔室"
            if is_custom_upload_lot(lot_id)
            else "当前批次未检测到统计学显著的单一嫌疑腔室，暂不自动锁定机台"
        )
        summary = (
            f"[确定性规则报告 · {fallback_reason}] 晶圆 {wafer_id}（批次 {lot_id}）良率 {yield_pct:.2f}%，"
            f"缺陷模式判定为 {final_pattern}{'（复合缺陷）' if is_composite else ''}；"
            f"{no_suspect_note}。"
        )
        d2_problem = f"批次 {lot_id} 晶圆 {wafer_id} 出现 {final_pattern} 缺陷，实测良率 {yield_pct:.2f}%。"
        d4_root = " ".join(mech_parts) or (
            f"{no_suspect_note}，需结合空间缺陷机理、机台 PM 与 FDC 波形进一步排查。"
        )
        d3_containment = [
            (
                "隔离当前上传异常晶圆待 PIE/YE 复核，补充对应批次 MES 过站路由前避免误停无关机台"
                if is_custom_upload_lot(lot_id)
                else "隔离当前异常晶圆待 PIE/YE 复核，避免在未锁定嫌疑腔室前误停无关机台"
            ),
            "核对同批次对照晶圆缺陷分布及关联工序近期 PM 日志",
        ]
        d6_verification = [
            "完成机台维护后连续追踪 2 批控片（Monitor Wafer）良率恢复至 >= 96%",
            "确认 Wafer Map 空间缺陷模式完全消失",
        ]

    # Surface human-rejected pitfall warnings on deterministic fallback reports as well
    # (cited only at top-level cited_evidence_ids, never as positive hypothesis evidence).
    valid_pitfalls = (
        []
        if is_normal_pattern
        else [
            p
            for p in (pitfalls or [])
            if isinstance(p, dict) and str(p.get("evidence_id") or "").strip().startswith("PITFALL-")
        ][:2]
    )
    if valid_pitfalls:
        pitfall_eids: list[str] = []
        pitfall_notes: list[str] = []
        for p in valid_pitfalls:
            peid = str(p.get("evidence_id") or "").strip()
            if peid not in cited:
                cited.append(peid)
            pitfall_eids.append(peid)
            p_reason = str(p.get("rejection_reason") or "历史驳回").strip()
            p_tool_desc = "/".join(
                x
                for x in (
                    str(p.get("root_step") or "").strip(),
                    str(p.get("root_tool") or "").strip(),
                    str(p.get("root_chamber") or "").strip(),
                )
                if x
            )
            p_note = str(p.get("reviewer_note") or "").strip()
            detail_parts = [p_reason]
            if p_tool_desc:
                detail_parts.append(f"原误判 {p_tool_desc}")
            if p_note:
                detail_parts.append(f"批注：{p_note[:60]}")
            pitfall_notes.append(f"{peid}（{'；'.join(detail_parts)}）")
        d4_root = f"{d4_root} 历史驳回避坑警示：{'；'.join(pitfall_notes)}，请核实 WAT/FDC 实测数据避免重复误判。"
        d3_containment.append(
            f"复核历史驳回避坑项（{', '.join(pitfall_eids)}），确认无重复误归因后再执行停机"
        )

    return {
        "defect_pattern": final_pattern,
        "is_composite": is_composite,
        "severity": severity,
        "executive_summary": summary,
        "root_cause_hypotheses": hyps,
        "cited_evidence_ids": cited,
        "eight_d_draft": {
            "d2_problem": d2_problem,
            "d3_containment": d3_containment,
            "d4_root_cause": d4_root,
            "d5_corrective_actions": actions[:4],
            "d6_verification": d6_verification,
        },
        "generation_mode": f"deterministic_fallback:{fallback_reason}",
    }


def _sanitize_md_cell(val: Any, default: str = "-") -> str:
    """Escape pipe/newline characters so dynamic fields never break Markdown tables."""
    if val is None:
        return default
    text = str(val).replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
    return text or default


def _format_metric(val: Any, precision: int = 2, default: str = "--") -> str:
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return f"{num:.{precision}f}"


def _extract_fdc_trace_entries(trace: Any) -> list[dict[str, Any]]:
    """Extract query_fdc_equipment_health tool results from persisted analysis trace."""
    if not isinstance(trace, list):
        return []
    entries: list[dict[str, Any]] = []
    for item in trace:
        if not isinstance(item, dict) or item.get("node") != "tool_call":
            continue
        data = item.get("data")
        if not isinstance(data, dict) or data.get("tool") != "query_fdc_equipment_health":
            continue
        res = data.get("result")
        if isinstance(res, dict):
            entries.append(res)
    return entries


def _render_fdc_evidence_section(trace: Any) -> list[str]:
    """Render cross-system FDC-01 root sensors & PCA T2/SPE evidence summary for 8D Markdown."""
    entries = _extract_fdc_trace_entries(trace)
    if not entries:
        return []

    rendered_blocks: list[list[str]] = []
    for idx, res in enumerate(entries, start=1):
        status = str(res.get("status") or "").strip()
        connected = bool(res.get("connected"))
        step_id = _sanitize_md_cell(res.get("step_id"))
        tool_id = _sanitize_md_cell(res.get("tool_id"))
        chamber_id = _sanitize_md_cell(res.get("chamber_id"))
        eid = _sanitize_md_cell(res.get("evidence_id") or f"FDC-{idx:02d}")

        if connected and status == "anomaly_detected":
            machine_model = str(res.get("machine_model") or "").strip()
            model_suffix = f"（{machine_model}）" if machine_model else ""
            block: list[str] = [
                f"### {eid} · {step_id} / {tool_id} / {chamber_id}{model_suffix}",
                (
                    f"- **关联 FDC 晶圆 / 实验**: `{_sanitize_md_cell(res.get('fdc_wafer_id'))}` · "
                    f"实验 `{_sanitize_md_cell(res.get('experiment'))}` · "
                    f"健康度 `{_format_metric(res.get('health_index'), 1)}` · "
                    f"主导异常变量 `{_sanitize_md_cell(res.get('top_variable'))}`"
                    f"（子系统 `{_sanitize_md_cell(res.get('primary_subsystem'))}`）"
                ),
            ]

            pca = res.get("pca") if isinstance(res.get("pca"), dict) else {}
            t2_str = _format_metric(pca.get("t2"), 2)
            spe_str = _format_metric(pca.get("spe"), 2)
            if t2_str != "--" or spe_str != "--":
                t2_thr = _format_metric(pca.get("t2_threshold"), 2, "")
                spe_thr = _format_metric(pca.get("spe_threshold"), 2, "")
                t2_part = f"T² = `{t2_str}`" + (f" (阈值 {t2_thr})" if t2_thr else "")
                spe_part = f"SPE = `{spe_str}`" + (f" (阈值 {spe_thr})" if spe_thr else "")
                mv_raw = pca.get("is_mv_anomaly")
                mv_str = "是" if mv_raw is True else ("否" if mv_raw is False else "--")
                block.append(f"- **多变量 PCA 监控**: {t2_part} · {spe_part} · 多变量异常判定: `{mv_str}`")

            causal = res.get("causal_summary") if isinstance(res.get("causal_summary"), dict) else {}
            roots = [str(x).strip() for x in (causal.get("likely_upstream_roots") or []) if str(x).strip()]
            symptoms = [str(x).strip() for x in (causal.get("likely_downstream_symptoms") or []) if str(x).strip()]
            if roots or symptoms:
                root_txt = ", ".join(roots) if roots else "-"
                sym_txt = ", ".join(symptoms) if symptoms else "-"
                block.append(f"- **跨子系统因果链路**: 上游根因 `{_sanitize_md_cell(root_txt)}` -> 下游症状 `{_sanitize_md_cell(sym_txt)}`")

            root_sensors = [s for s in (res.get("root_cause_sensors") or []) if isinstance(s, dict)]
            down_sensors = [s for s in (res.get("downstream_sensors") or []) if isinstance(s, dict)]
            if root_sensors or down_sensors:
                block.extend(
                    [
                        "",
                        "| 角色 | 传感器变量 | 子系统 | Step | 最大 \\|Z\\| | 异常形态 |",
                        "|---|---|---|---:|---:|---|",
                    ]
                )
                for role_label, sensor_list in (("上游根因", root_sensors[:4]), ("下游症状", down_sensors[:2])):
                    for s in sensor_list:
                        shape = s.get("shape_label") or s.get("shape") or "-"
                        block.append(
                            f"| {role_label} | {_sanitize_md_cell(s.get('variable'))} | "
                            f"{_sanitize_md_cell(s.get('subsystem'))} | {_sanitize_md_cell(s.get('step'))} | "
                            f"{_format_metric(s.get('max_z'), 2)} | {_sanitize_md_cell(shape)} |"
                        )

            related_cases = [
                _sanitize_md_cell(c.get("title") or c.get("chunk_id"), "")
                for c in (res.get("related_cases") or [])[:3]
                if isinstance(c, dict)
            ]
            related_cases = [c for c in related_cases if c]
            if related_cases:
                block.append(f"- **关联 FDC 历史案例**: {'；'.join(related_cases)}")

            rendered_blocks.append(block)
        elif connected and status == "no_active_alarms":
            rendered_blocks.append(
                [
                    f"- **{eid} ({step_id} / {tool_id} / {chamber_id})**: "
                    f"实验 `{_sanitize_md_cell(res.get('experiment'))}` 实时探针在线，当前腔室无活跃传感器异常告警。"
                ]
            )
        elif status == "fdc_unreachable":
            rendered_blocks.append(
                [
                    f"- **FDC 探针 ({step_id} / {tool_id} / {chamber_id})**: "
                    f"远端 FDC 服务不可达或超时，已自动降级不影响 YMS 归因。"
                ]
            )

    if not rendered_blocks:
        return []
    lines = ["", "## 跨系统 FDC 设备证据摘要（YMS ↔ FDC）"]
    for block in rendered_blocks:
        lines.extend(block)
    return lines


def render_8d_markdown(analysis: dict[str, Any]) -> str:
    """Render a persisted analysis record into a clean Markdown 8D Yield Analysis Report."""
    rep = analysis.get("report") if isinstance(analysis.get("report"), dict) else {}
    d8 = rep.get("eight_d_draft") if isinstance(rep.get("eight_d_draft"), dict) else {}
    hyps = rep.get("root_cause_hypotheses") if isinstance(rep.get("root_cause_hypotheses"), list) else []

    lines = [
        f"# 8D 晶圆良率异常分析报告（{analysis.get('analysis_id', '')}）",
        "",
        f"- **晶圆 ID**: `{analysis.get('wafer_id', '')}`",
        f"- **批次 ID**: `{analysis.get('lot_id', '')}`",
        f"- **缺陷模式**: `{rep.get('defect_pattern', analysis.get('final_pattern', ''))}`{' (复合缺陷)' if rep.get('is_composite') else ''}",
        f"- **实测良率**: `{analysis.get('yield_pct', '')}%`",
        f"- **视觉路由**: `{analysis.get('vision_route', '')}`",
        f"- **复核状态**: `{analysis.get('status', '')}`",
        f"- **生成时间**: `{analysis.get('created_at', '')}`",
        "",
        "## D1 / 执行摘要",
        str(rep.get("executive_summary") or ""),
        "",
        "## D2 / 问题描述",
        str(d8.get("d2_problem") or ""),
        "",
        "## D3 / 临时围堵措施（Containment）",
    ]
    for item in d8.get("d3_containment") or []:
        lines.append(f"- {item}")

    lines.extend(["", "## D4 / 根因分析与嫌疑机台矩阵", str(d8.get("d4_root_cause") or ""), ""])
    if hyps:
        lines.append("| 工序 | 机台 | 腔室 | 置信度 | 证据 ID | 归因说明 |")
        lines.append("|---|---|---|---:|---|---|")
        for h in hyps:
            if not isinstance(h, dict):
                continue
            eids = ", ".join(str(x) for x in (h.get("evidence_ids") or []))
            conf_str = _format_metric(h.get("confidence"), 2)
            lines.append(
                f"| {_sanitize_md_cell(h.get('step_id'))} | {_sanitize_md_cell(h.get('tool_id'))} | "
                f"{_sanitize_md_cell(h.get('chamber_id'))} | {conf_str} | `{eids}` | "
                f"{_sanitize_md_cell(h.get('rationale'), '')} |"
            )

    lines.extend(_render_fdc_evidence_section(analysis.get("trace")))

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
