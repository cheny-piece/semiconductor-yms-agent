from __future__ import annotations

import asyncio
import json
import math
import re
import time
from typing import Any

import numpy as np

from app.config import Settings, get_settings
from app.http_pool import borrow_async_client
from app.utils import extract_json_object as _extract_json_object, sanitize_json_value
from app.vision.features import DEFECT_CLASSES, render_wafer_png_base64
from app.vision.onnx_infer import VisionPrediction


_CANONICAL_DEFECT_MAP: dict[str, str] = {}
for _cls in DEFECT_CLASSES:
    _norm = re.sub(r"[\s_]+", "-", _cls.strip().lower())
    _CANONICAL_DEFECT_MAP[_norm] = _cls
    _CANONICAL_DEFECT_MAP[_norm.replace("-", "")] = _cls

for _zh_alias, _zh_canonical in (
    ("边缘环状缺陷", "Edge-Ring"),
    ("边缘环缺陷", "Edge-Ring"),
    ("边缘环", "Edge-Ring"),
    ("中心聚集缺陷", "Center"),
    ("中心聚集", "Center"),
    ("中心不良", "Center"),
    ("中心区域失效", "Center"),
    ("机械手划伤", "Scratch"),
    ("弧形划痕", "Scratch"),
    ("线状划痕", "Scratch"),
    ("微划痕", "Scratch"),
    ("划痕", "Scratch"),
    ("划伤", "Scratch"),
    ("甜甜圈中环缺陷", "Donut"),
    ("甜甜圈", "Donut"),
    ("中环缺陷", "Donut"),
    ("圆环失效", "Donut"),
    ("单侧边缘局部缺陷", "Edge-Loc"),
    ("单侧边缘局部", "Edge-Loc"),
    ("单侧边缘失效", "Edge-Loc"),
    ("边缘局部", "Edge-Loc"),
    ("边沿局部", "Edge-Loc"),
    ("非中心局部块状缺陷", "Loc"),
    ("局部块状", "Loc"),
    ("局部团块", "Loc"),
    ("全片随机分布缺陷", "Random"),
    ("随机缺陷", "Random"),
    ("随机散点", "Random"),
    ("全片散点", "Random"),
    ("均匀散点", "Random"),
    ("整片大面积失效", "Near-full"),
    ("整片失效", "Near-full"),
    ("整片不良", "Near-full"),
    ("全片失效", "Near-full"),
    ("正常", "none"),
    ("无缺陷", "none"),
):
    _CANONICAL_DEFECT_MAP[_zh_alias] = _zh_canonical


_VLM_PAREN_ANNOTATION_RE = re.compile(r"\s*[(\[（【]([^)\]）】]*)[)\]）】]\s*")
_VLM_COMPOSITE_SPLIT_RE = re.compile(r"[+/,，;；&、|]+|\s*(?:和|与|及|叠加)\s*")


def _lookup_canonical_defect(candidate: str) -> str | None:
    cleaned = re.sub(r"[\s_]+", "-", candidate.strip().lower())
    if not cleaned:
        return None
    return _CANONICAL_DEFECT_MAP.get(cleaned) or _CANONICAL_DEFECT_MAP.get(cleaned.replace("-", ""))


def _normalize_defect_label(raw: Any) -> str | None:
    """Normalize case/spacing/hyphen/Chinese/parenthetical variants into a canonical DEFECT_CLASSES label."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    direct = _lookup_canonical_defect(text)
    if direct is not None:
        return direct
    # Strip parenthetical annotations such as "Edge-Ring（边缘环）" or "Scratch (划痕)"
    without_parens = _VLM_PAREN_ANNOTATION_RE.sub(" ", text).strip()
    if without_parens and without_parens != text:
        mapped = _lookup_canonical_defect(without_parens)
        if mapped is not None:
            return mapped
    # Fallback: handle labels wrapped entirely in parentheses such as "（边缘环）"
    for match in _VLM_PAREN_ANNOTATION_RE.finditer(text):
        inner = match.group(1).strip()
        if inner:
            mapped_inner = _lookup_canonical_defect(inner)
            if mapped_inner is not None:
                return mapped_inner
    return None


def _parse_vlm_labels(
    parsed: dict[str, Any],
    fallback_label: str,
    default_composite: bool,
) -> tuple[str, str | None, bool]:
    """Parse & sanitize VLM primary/secondary defect labels including composite 'A+B' and Chinese annotated outputs."""
    raw_final = parsed.get("final_label")
    inferred_secondary: str | None = None
    final_label: str | None = None

    if isinstance(raw_final, str) and raw_final.strip():
        direct = _normalize_defect_label(raw_final)
        if direct is not None:
            final_label = direct
        else:
            parts = [p.strip() for p in _VLM_COMPOSITE_SPLIT_RE.split(raw_final) if p.strip()]
            valid_parts: list[str] = []
            for p in parts:
                norm_p = _normalize_defect_label(p)
                if norm_p and norm_p != "none" and norm_p not in valid_parts:
                    valid_parts.append(norm_p)
            if valid_parts:
                final_label = valid_parts[0]
                if len(valid_parts) >= 2:
                    inferred_secondary = valid_parts[1]

    if final_label is None:
        final_label = fallback_label

    raw_secondary = parsed.get("secondary_label")
    explicit_secondary = _normalize_defect_label(raw_secondary)
    if explicit_secondary in {None, "none", final_label}:
        explicit_secondary = None
    secondary_label = explicit_secondary or (
        inferred_secondary if inferred_secondary not in {None, "none", final_label} else None
    )

    raw_comp = parsed.get("is_composite", default_composite)
    if isinstance(raw_comp, bool):
        is_composite = raw_comp
    elif isinstance(raw_comp, str):
        is_composite = raw_comp.strip().lower() in {"true", "1", "yes"}
    else:
        is_composite = bool(raw_comp)

    if final_label == "none" and secondary_label is not None:
        final_label = secondary_label
        secondary_label = None
        is_composite = False
    elif secondary_label is not None:
        is_composite = True
    elif final_label == "none":
        is_composite = False

    return final_label, secondary_label, is_composite


def _normalize_message_content(content: Any) -> str:
    """Normalize OpenAI-compatible string or multimodal content-part lists into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


async def review_wafer_with_vlm(
    wafer_map: np.ndarray,
    onnx_pred: VisionPrediction,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Optionally review low-confidence / composite wafer maps with an OpenAI-compatible VLM."""
    cfg = settings or get_settings()
    t0 = time.perf_counter()

    if not cfg.vision_vlm_enabled or not cfg.vlm_api_key:
        return _text_feature_fallback(onnx_pred, reason="vlm_not_configured")

    png_b64 = await asyncio.to_thread(render_wafer_png_base64, wafer_map, 256)
    prompt = (
        "你是半导体晶圆良率（YMS）视觉复核专家。请观察这张晶圆图（绿色=良片Die，红色=失效Die，深灰=晶圆外空白）。\n"
        f"本地ONNX小模型初筛结果：Top1={onnx_pred.top1_label} ({onnx_pred.top1_prob:.2f})，"
        f"Top2={onnx_pred.top2_label} ({onnx_pred.top2_prob:.2f})，"
        f"触发复核原因={', '.join(onnx_pred.vlm_trigger_reasons)}。\n"
        f"空间统计摘要：{json.dumps(sanitize_json_value(onnx_pred.feature_summary), ensure_ascii=False, allow_nan=False)}\n"
        f"请从以下9类中给出最终主类别：{', '.join(DEFECT_CLASSES)}，并判断是否属于复合缺陷（例如边缘环+划痕叠加）。\n"
        "注意：final_label 与 secondary_label 仅填上述标准英文类别名，勿附加中文或括号说明；无次缺陷时 secondary_label 填 null。\n"
        "严格仅返回JSON对象（不要Markdown围栏）：\n"
        '{"final_label":"<9类英文之一>","is_composite":true/false,"secondary_label":"<无则null>","visual_observation":"<40字以内中文描述红点空间形态与方位>","confidence":0.85}'
    )

    payload = {
        "model": cfg.vlm_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                ],
            }
        ],
        "max_tokens": 220,
        "temperature": 0.1,
    }

    url = f"{cfg.vlm_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {cfg.vlm_api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with borrow_async_client(timeout=25.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        raw_content = _normalize_message_content(data["choices"][0]["message"]["content"])
        parsed = _extract_json_object(raw_content)
        if parsed is None:
            return _text_feature_fallback(onnx_pred, reason="vlm_invalid_json")
        default_composite = onnx_pred.feature_summary.get("composite_score", 0) >= 0.5
        final_label, secondary_label, is_composite = _parse_vlm_labels(
            parsed=parsed,
            fallback_label=onnx_pred.top1_label,
            default_composite=default_composite,
        )

        default_conf = max(onnx_pred.top1_prob, 0.80)
        raw_conf = parsed.get("confidence", default_conf)
        if isinstance(raw_conf, bool):
            confidence = default_conf
        else:
            try:
                confidence = float(raw_conf)
                if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
                    confidence = default_conf
            except (TypeError, ValueError):
                confidence = default_conf

        raw_usage = data.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        return {
            "evidence_id": "VLM-01",
            "route": "vlm_reviewed",
            "model": cfg.vlm_model,
            "final_label": final_label,
            "is_composite": is_composite,
            "secondary_label": secondary_label,
            "visual_observation": str(parsed.get("visual_observation") or raw_content[:120]),
            "confidence": confidence,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "usage": usage,
        }
    except Exception as exc:
        return _text_feature_fallback(onnx_pred, reason=f"vlm_error:{type(exc).__name__}")


def _text_feature_fallback(onnx_pred: VisionPrediction, reason: str) -> dict[str, Any]:
    s = onnx_pred.feature_summary if isinstance(onnx_pred.feature_summary, dict) else {}
    raw_rings = s.get("radial_ring_fail_rates")
    rings = [0.0, 0.0, 0.0, 0.0, 0.0]
    if isinstance(raw_rings, (list, tuple)):
        for idx in range(min(5, len(raw_rings))):
            try:
                val = float(raw_rings[idx])
                rings[idx] = val if math.isfinite(val) else 0.0
            except (TypeError, ValueError):
                rings[idx] = 0.0
    raw_comp_score = s.get("composite_score", 0.0)
    comp_score = (
        float(raw_comp_score)
        if isinstance(raw_comp_score, (int, float))
        and not isinstance(raw_comp_score, bool)
        and math.isfinite(raw_comp_score)
        else 0.0
    )
    raw_edge_cov = s.get("edge_coverage_ratio", 0.0)
    edge_cov = (
        float(raw_edge_cov)
        if isinstance(raw_edge_cov, (int, float))
        and not isinstance(raw_edge_cov, bool)
        and math.isfinite(raw_edge_cov)
        else 0.0
    )
    raw_scratch = s.get("scratch_line_peak", 0.0)
    scratch_peak = (
        float(raw_scratch)
        if isinstance(raw_scratch, (int, float))
        and not isinstance(raw_scratch, bool)
        and math.isfinite(raw_scratch)
        else 0.0
    )
    final_label = _normalize_defect_label(onnx_pred.top1_label) or str(onnx_pred.top1_label or "none")
    is_composite = bool(comp_score >= 0.5 and final_label != "none")
    secondary_label: str | None = None
    if is_composite:
        cand_secondary = _normalize_defect_label(onnx_pred.top2_label)
        if cand_secondary not in {None, "none", final_label}:
            secondary_label = cand_secondary

    obs = (
        f"空间统计复核（降级:{reason}）：中心环失效{rings[0]*100:.1f}%、中环{rings[2]*100:.1f}%、"
        f"边缘环{rings[4]*100:.1f}%，边缘覆盖率{edge_cov*100:.1f}%，"
        f"划痕峰值{scratch_peak:.2f}。"
    )
    return {
        "evidence_id": "VLM-01",
        "route": "text_fallback",
        "model": "deterministic_spatial_fallback",
        "final_label": final_label,
        "is_composite": is_composite,
        "secondary_label": secondary_label,
        "visual_observation": obs,
        "confidence": onnx_pred.top1_prob,
        "latency_ms": 0.5,
        "usage": {},
    }
