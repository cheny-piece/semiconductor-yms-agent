from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from typing import Any, AsyncGenerator

import duckdb
import numpy as np

from app.agent.knowledge import compact_documents_for_llm, search_knowledge_and_cases, search_rejected_pitfalls
from app.agent.tools import DUCKDB_SCHEMA_HINT, YmsToolExecutor, build_tool_schemas
from app.agent.verifier import (
    CANONICAL_DEFECT_CLASSES,
    _extract_entity_tuple,
    build_deterministic_fallback_report,
    collect_valid_entities,
    normalize_defect_pattern,
    verify_report,
)
from app.analytics.commonality import (
    run_lot_commonality_analysis,
    run_lot_commonality_with_wafer_routing,
)
_DEFAULT_RUN_LOT_COMMONALITY = run_lot_commonality_analysis
from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import Settings, get_settings
from app.db.sqlite_store import YmsSqliteStore
from app.http_pool import borrow_async_client
from app.hub.fdc_client import list_fdc_bridge_targets, resolve_fdc_bridge_mapping
from app.utils import (
    extract_json_object as _extract_json_obj,
    is_custom_upload_lot,
    normalize_lot_id,
    safe_nonneg_int as _safe_nonneg_int,
    sanitize_json_value,
)
from app.vision.onnx_infer import VisionPrediction, WaferOnnxClassifier
from app.vision.vlm_reviewer import _text_feature_fallback, review_wafer_with_vlm


_MAX_TOOL_CALLS_PER_STEP = 6


def _reject_nonstandard_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


def _parse_tool_call_arguments(
    fn_name: str,
    raw_args: Any,
) -> tuple[dict[str, Any], str | None]:
    """Parse tool-call arguments strictly as a JSON object; never silently coerce malformed JSON to {}."""
    label = fn_name or "unknown"
    if raw_args is None:
        return {}, None
    if isinstance(raw_args, dict):
        return raw_args, None
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}, None
        try:
            parsed = json.loads(stripped, parse_constant=_reject_nonstandard_json_constant)
        except json.JSONDecodeError as exc:
            return {}, f"Malformed JSON arguments for tool '{label}': {exc.msg} (pos {exc.pos})."
        except ValueError as exc:
            return {}, f"Malformed JSON arguments for tool '{label}': {exc}."
        if not isinstance(parsed, dict):
            return {}, f"Tool '{label}' arguments must be a JSON object, got {type(parsed).__name__}."
        return parsed, None
    return {}, f"Tool '{label}' arguments must be a JSON object, got {type(raw_args).__name__}."


SYSTEM_PROMPT = f"""你是半导体晶圆厂资深 YMS（良率管理系统）首席归因分析师。
你的职责是基于：
1) 本地 ONNX 视觉小模型初筛结果（证据 ID: ONNX-01）与可选 VLM 视觉复核结果（VLM-01），
2) 确定性 Fisher 精确检验共性归因结果（STAT-01..），
3) 你自己调用只读工具（DuckDB SQL 下钻、机台历史趋势、相似晶圆、工艺知识库）拿到的硬证据，
做出严谨、可追溯、零幻觉的晶圆良率归因，并起草 8D 报告。

{DUCKDB_SCHEMA_HINT}

严格规则：
- 最多调用 3~4 次只读工具来交叉验证嫌疑机台（比如查嫌疑腔室 vs 其他腔室的 WAT 指标差异、查该机台近期 RF 时长与 PM 记录、查对应缺陷机理手册；仅当嫌疑工序/机台命中上下文 `fdc_bridge_targets` 或 `matched_fdc_bridges` 中的刻蚀探针映射时，才调用 `query_fdc_equipment_health` 并务必传入 `step_id`、`tool_id` 与 `chamber_id` 拉取 `FDC-01`；对 CVD/CMP/LITHO 等非刻蚀或未注册探针的工序严禁无效调用 FDC 工具）。
- 优先结合 Benjamini-Hochberg FDR 校正显著性（`p_value_fdr < 0.05`）与当前晶圆实际过站路由 `wafer_routing`（及嫌疑项的 `wafer_visited` 标记）做归因交叉核验：不要将当前晶圆未经过（`wafer_visited: false`）的腔室强行归因为该单片根因；若 `commonality_summary.composite_unmasked` 为 `true`（复合双腔室去遮蔽），请同时关注 `residual_p_value_fdr` 并核对当前晶圆实际经过的嫌疑腔室；当 `final_pattern == "none"`（正常晶圆，无明显空间缺陷）时，必须将 `defect_pattern` 设为 `"none"`、`is_composite` 设为 `false` 且 `root_cause_hypotheses` 设为 `[]`；当批次内无任何统计显著腔室（所有嫌疑项 `is_significant` 均为 `false`）且无 SQL/FDC 强实证时，也不应强行锁定单一腔室。
- **绝对禁止编造任何未出现在工具返回或初始证据中的 `evidence_id`、机台名、腔室名或数字**；未调用 `search_yms_knowledge` 时严禁引用 `KB-*` 或 `CASE-*`；若上下文已预注入 `rejected_pitfalls`（`PITFALL-*`），务必先交叉核验并避免重复历史被驳回的错误归因，可在顶层 `cited_evidence_ids` 中引用已注入的 `PITFALL-*`，但**严禁**将 `PITFALL-*` 作为 `root_cause_hypotheses[].evidence_ids` 的唯一正向证据或直接复刻其中被驳回的错误机台。
- 当 `is_composite` 为 `true` 时，请在 `root_cause_hypotheses` 中尽量分别归因各缺陷分量对应的嫌疑工序/机台/腔室（每条假设的 `step_id`/`tool_id`/`chamber_id` 必须严格属于当前晶圆 `wafer_routing` 实际过站腔室）；若当前为独立 CSV 上传（`lot_id == 'CUSTOM_UPLOAD'`），即使调用了跨批次 SQL/历史/FDC 工具作背景参考，也因无当前晶圆 MES 过站路由而必须将 `root_cause_hypotheses` 设为 `[]`，严禁将跨批次或虚构机台/腔室写入根因假设。
- 当收集够证据后，直接输出**严格 JSON 对象**（不要 Markdown 代码块，不要多余解释），字段结构如下：
{{
  "defect_pattern": "<标准英文缺陷类别：Center|Donut|Edge-Loc|Edge-Ring|Loc|Random|Scratch|Near-full|none；复合缺陷用 + 连接如 Edge-Ring+Scratch，严禁附加中文括号说明>",
  "is_composite": true/false,
  "severity": "normal|medium|high|critical",
  "executive_summary": "<80字以内中文核心结论>",
  "root_cause_hypotheses": [
    {{
      "step_id": "<工序>",
      "tool_id": "<机台>",
      "chamber_id": "<腔室>",
      "confidence": 0.92,
      "rationale": "<结合统计p值、SQL/WAT/PM数据与工艺机理的精简说明>",
      "evidence_ids": ["STAT-01", "SQL-01"]
    }}
  ],
  "cited_evidence_ids": ["ONNX-01", "STAT-01", "SQL-01"],
  "eight_d_draft": {{
    "d2_problem": "<问题描述>",
    "d3_containment": ["<临时围堵1>", "<临时围堵2>"],
    "d4_root_cause": "<根因分析>",
    "d5_corrective_actions": ["<纠正措施1>", "<纠正措施2>"],
    "d6_verification": ["<验证计划1>", "<验证计划2>"]
  }}
}}
"""


def _compact_related_cases_for_llm(
    cases: list[Any],
    *,
    max_items: int = 3,
    max_body_chars: int = 200,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in cases:
        if not isinstance(item, dict):
            continue
        entry: dict[str, Any] = {}
        for k in ("chunk_id", "title", "subsystem", "score"):
            if item.get(k) is not None and item.get(k) != "":
                entry[k] = item[k]
        body_raw = item.get("body") if item.get("body") is not None else item.get("text")
        if body_raw is not None:
            body_str = str(body_raw).strip()
            if body_str:
                entry["body"] = body_str[:max_body_chars]
        if entry:
            out.append(entry)
        if len(out) >= max_items:
            break
    return out


def _normalize_assistant_tool_call_message(
    msg: dict[str, Any],
    step: int,
) -> tuple[dict[str, Any], list[tuple[str, str, Any]]]:
    """Sanitize LLM assistant tool_calls so every entry has a matching id/type/function paired 1:1 with tool replies."""
    raw_tool_calls = msg.get("tool_calls")
    tool_calls_list = raw_tool_calls if isinstance(raw_tool_calls, list) else []
    normalized_tool_calls: list[dict[str, Any]] = []
    parsed_calls: list[tuple[str, str, Any]] = []

    for tc_idx, tc in enumerate(tool_calls_list):
        tc_dict = tc if isinstance(tc, dict) else {}
        tc_id = str(tc_dict.get("id") or f"tc-fallback-{step + 1}-{tc_idx + 1}").strip() or f"tc-fallback-{step + 1}-{tc_idx + 1}"
        fn_block = tc_dict.get("function") if isinstance(tc_dict.get("function"), dict) else {}
        fn_name = str(fn_block.get("name") or "").strip()
        raw_args = fn_block.get("arguments")
        if isinstance(raw_args, str):
            serialized_args = raw_args
        elif raw_args is None:
            serialized_args = "{}"
        else:
            serialized_args = json.dumps(
                sanitize_json_value(raw_args),
                ensure_ascii=False,
                allow_nan=False,
            )
        normalized_tool_calls.append(
            {
                "id": tc_id,
                "type": "function",
                "function": {
                    "name": fn_name or "unknown",
                    "arguments": serialized_args,
                },
            }
        )
        parsed_calls.append((tc_id, fn_name, raw_args))

    raw_content = msg.get("content")
    content_val = (
        raw_content
        if isinstance(raw_content, str)
        else ("" if raw_content is None else str(raw_content))
    )
    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "content": content_val,
        "tool_calls": normalized_tool_calls,
    }
    return assistant_msg, parsed_calls


def _format_tool_result_for_llm(tool_res: dict[str, Any], max_chars: int = 2400) -> str:
    """Condense tool payloads cleanly without breaking JSON, emitting NaN/Inf, or overflowing max_chars."""
    safe_max = max(256, int(max_chars))
    ordered: dict[str, Any] = {}
    for key in ("ok", "evidence_id", "purpose", "step_id", "tool_id", "chamber_id", "connected"):
        if key in tool_res:
            ordered[key] = tool_res[key]
    for k, v in tool_res.items():
        if k in ordered or k in {"sparklines", "feature_vector"}:
            continue
        ordered[k] = v

    raw = json.dumps(sanitize_json_value(ordered), ensure_ascii=False, allow_nan=False)
    if len(raw) <= safe_max:
        return raw

    compact = dict(ordered)
    for list_key, keep_n in (
        ("rows", 5),
        ("recent_records", 5),
        ("matches", 4),
        ("alarms", 3),
        ("top_sensors", 5),
        ("root_cause_sensors", 4),
        ("downstream_sensors", 2),
    ):
        val = compact.get(list_key)
        if isinstance(val, list) and len(val) > keep_n:
            compact[list_key] = val[:keep_n]
            compact[f"{list_key}_truncated"] = True

    if isinstance(compact.get("documents"), list):
        compact["documents"] = compact_documents_for_llm(
            compact["documents"],
            max_positive=3,
            max_pitfalls=2,
            max_mechanism_chars=200,
        )

    if isinstance(compact.get("related_cases"), list):
        orig_cases = compact["related_cases"]
        compact["related_cases"] = _compact_related_cases_for_llm(
            orig_cases,
            max_items=3,
            max_body_chars=200,
        )
        if len(orig_cases) > len(compact["related_cases"]):
            compact["related_cases_truncated"] = True

    raw = json.dumps(sanitize_json_value(compact), ensure_ascii=False, allow_nan=False)
    if len(raw) <= safe_max:
        return raw

    for list_key in ("rows", "recent_records", "matches", "alarms", "top_sensors", "root_cause_sensors", "downstream_sensors"):
        val = compact.get(list_key)
        if isinstance(val, list) and len(val) > 2:
            compact[list_key] = val[:2]
            compact[f"{list_key}_truncated"] = True
    if isinstance(compact.get("related_cases"), list):
        orig_len = len(compact["related_cases"])
        compact["related_cases"] = _compact_related_cases_for_llm(
            compact["related_cases"],
            max_items=2,
            max_body_chars=120,
        )
        if orig_len > len(compact["related_cases"]):
            compact["related_cases_truncated"] = True
    final_raw = json.dumps(sanitize_json_value(compact), ensure_ascii=False, allow_nan=False)
    hard_cap = max(safe_max * 2, 4800)
    if len(final_raw) <= hard_cap:
        return final_raw

    # In-place string leaf truncation preserves all structured keys (documents, pca, causal_summary, related_cases)
    str_cap = min(300, max(120, safe_max // 3))
    truncated_any = False

    def _shrink_strings(obj: Any) -> Any:
        nonlocal truncated_any
        if isinstance(obj, str):
            if len(obj) > str_cap:
                truncated_any = True
                return obj[:str_cap] + "...[truncated]"
            return obj
        if isinstance(obj, dict):
            return {k: _shrink_strings(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_shrink_strings(item) for item in obj]
        return obj

    shrunk = _shrink_strings(compact)
    if truncated_any and isinstance(shrunk, dict):
        shrunk["fields_truncated"] = True
    shrunk_raw = json.dumps(sanitize_json_value(shrunk), ensure_ascii=False, allow_nan=False)
    if len(shrunk_raw) <= hard_cap:
        return shrunk_raw

    # Final hard cap for pathological payloads (e.g., hundreds of unexpected keys)
    summary_stub: dict[str, Any] = {"truncated": True}
    for key in ("ok", "evidence_id", "error_type", "step_id", "tool_id", "chamber_id", "connected", "status", "row_count"):
        if key in compact and compact[key] is not None:
            val = compact[key]
            summary_stub[key] = val[:120] if isinstance(val, str) else val
    stub_base = json.dumps(sanitize_json_value(summary_stub), ensure_ascii=False, allow_nan=False)
    preview_budget = hard_cap - len(stub_base) - 32
    if preview_budget > 32:
        preview_text = shrunk_raw[:preview_budget]
        while preview_text:
            candidate = dict(summary_stub)
            candidate["preview"] = preview_text
            encoded = json.dumps(sanitize_json_value(candidate), ensure_ascii=False, allow_nan=False)
            if len(encoded) <= hard_cap:
                return encoded
            preview_text = preview_text[: max(0, len(preview_text) - max(32, (len(encoded) - hard_cap)))]
    return stub_base


async def _call_deepseek_chat(
    messages: list[dict[str, Any]],
    settings: Settings,
    with_tools: bool = True,
    json_mode: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": settings.deepseek_model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": 1500,
    }
    if with_tools:
        payload["tools"] = build_tool_schemas(settings=settings)
        payload["tool_choice"] = "auto"
    elif json_mode:
        payload["response_format"] = {"type": "json_object"}

    headers = {
        "Authorization": f"Bearer {settings.deepseek_api_key}",
        "Content-Type": "application/json",
    }
    async with borrow_async_client(timeout=40.0) as client:
        resp = await client.post(
            f"{settings.deepseek_base_url}/chat/completions",
            headers=headers,
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()


def encode_wafer_map_snapshot(wafer_map: np.ndarray, max_dim: int = 128) -> dict[str, Any] | None:
    """Encode a 2D wafer map into a compact, lossless (up to max_dim) snapshot for trace replay."""
    try:
        arr = np.asarray(wafer_map)
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return None
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    if rows > max_dim or cols > max_dim:
        step_r = math.ceil(rows / max_dim)
        step_c = math.ceil(cols / max_dim)
        arr = arr[::step_r, ::step_c]
        rows, cols = int(arr.shape[0]), int(arr.shape[1])
    data = [
        "".join("1" if int(v) == 1 else ("2" if int(v) == 2 else "0") for v in row)
        for row in arr
    ]
    return {
        "encoding": "rows_str",
        "rows": rows,
        "cols": cols,
        "data": data,
    }


async def stream_yms_analysis(
    wafer_map: np.ndarray,
    wafer_id: str,
    lot_id: str,
    force_deep: bool = False,
    include_wafer_snapshot: bool = False,
    settings: Settings | None = None,
    duckdb_store: YmsDuckDBStore | None = None,
    sqlite_store: YmsSqliteStore | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Execute the full bounded YMS agent state-machine pipeline while streaming real-time SSE events."""
    cfg = settings or get_settings()
    ddb = duckdb_store or YmsDuckDBStore.from_settings(cfg)
    sdb = sqlite_store or YmsSqliteStore.from_settings(cfg)
    lot_id = normalize_lot_id(lot_id)
    is_custom_lot = is_custom_upload_lot(lot_id)
    analysis_id = f"YMS-{uuid.uuid4().hex[:8].upper()}"
    t_start = time.perf_counter()

    trace: list[dict[str, Any]] = []
    usage_totals = {"llm_calls": 0, "vlm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    # --- Node 1: Deterministic Feature Extraction + ONNX Classification ---
    yield {"event": "stage", "data": {"analysis_id": analysis_id, "node": "ingest_and_classify", "message": "正在提取 28 维晶圆空间特征并运行本地 ONNX 小模型..."}}

    def _run_onnx_predict() -> VisionPrediction:
        clf = WaferOnnxClassifier.get_instance(cfg)
        return clf.predict(wafer_map, settings=cfg)

    pred: VisionPrediction = await asyncio.to_thread(_run_onnx_predict)
    yield_pct = float(pred.feature_summary["yield_pct"])

    onnx_payload = {
        "evidence_id": "ONNX-01",
        "top1_label": pred.top1_label,
        "top1_prob": pred.top1_prob,
        "top2_label": pred.top2_label,
        "top2_prob": pred.top2_prob,
        "margin": pred.margin,
        "probabilities": pred.probabilities,
        "needs_vlm_review": pred.needs_vlm_review,
        "vlm_trigger_reasons": pred.vlm_trigger_reasons,
        "inference_ms": pred.inference_ms,
        "feature_summary": pred.feature_summary,
    }
    trace_onnx_payload = dict(onnx_payload)
    if include_wafer_snapshot or is_custom_lot:
        snapshot = encode_wafer_map_snapshot(wafer_map)
        if snapshot is not None:
            trace_onnx_payload["wafer_map_snapshot"] = snapshot
    trace.append({"node": "ingest_and_classify", "data": trace_onnx_payload})
    yield {"event": "classify", "data": onnx_payload}

    # --- 0-Token Fast Path for clearly normal wafers ---
    if (
        not force_deep
        and pred.top1_label == "none"
        and not pred.needs_vlm_review
        and yield_pct >= cfg.normal_yield_fast_pass_threshold
    ):
        report = {
            "defect_pattern": "none",
            "is_composite": False,
            "severity": "normal",
            "executive_summary": (
                f"[0-Token 快速放行] 晶圆 {wafer_id} 实测良率 {yield_pct:.2f}%（>= {cfg.normal_yield_fast_pass_threshold}%），"
                f"本地 ONNX 模型高置信度判定为正常（none, p={pred.top1_prob:.2f}），无需调用大模型。"
            ),
            "root_cause_hypotheses": [],
            "cited_evidence_ids": ["ONNX-01"],
            "eight_d_draft": {
                "d2_problem": f"晶圆 {wafer_id} 良率 {yield_pct:.2f}%，处于正常控制线内。",
                "d3_containment": ["无需围堵，正常放行流片。"],
                "d4_root_cause": "未检出系统性空间缺陷模式。",
                "d5_corrective_actions": ["保持当前机台监控基线。"],
                "d6_verification": ["按常规 SPC 抽检频率持续监控。"],
            },
            "generation_mode": "zero_token_fast_pass",
        }
        usage_totals["total_latency_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        usage_totals["estimated_cost_cny"] = 0.0
        await asyncio.to_thread(
            sdb.save_analysis,
            analysis_id=analysis_id,
            wafer_id=wafer_id,
            lot_id=lot_id,
            vision_route="onnx_fast_pass",
            final_pattern="none",
            yield_pct=yield_pct,
            status="fast_pass",
            report=report,
            trace=trace,
            usage=usage_totals,
        )
        yield {
            "event": "done",
            "data": {
                "analysis_id": analysis_id,
                "wafer_id": wafer_id,
                "lot_id": lot_id,
                "vision_route": "onnx_fast_pass",
                "status": "fast_pass",
                "report": report,
                "commonality": None,
                "usage": usage_totals,
            },
        }
        return

    # --- Node 2: Optional VLM Review for Low-Confidence / Composite Wafers ---
    vlm_result: dict[str, Any] | None = None
    vision_route = "onnx_only"
    final_pattern = pred.top1_label
    raw_comp_score = pred.feature_summary.get("composite_score", 0.0)
    comp_score = (
        float(raw_comp_score)
        if isinstance(raw_comp_score, (int, float))
        and not isinstance(raw_comp_score, bool)
        and math.isfinite(raw_comp_score)
        else 0.0
    )
    is_composite = bool(comp_score >= 0.5 and final_pattern != "none")

    if pred.needs_vlm_review:
        yield {
            "event": "stage",
            "data": {
                "analysis_id": analysis_id,
                "node": "vlm_review",
                "message": f"触发视觉复核（{', '.join(pred.vlm_trigger_reasons)}），正在路由至 {cfg.vlm_model}...",
            },
        }
        if not cfg.vision_vlm_enabled or not cfg.vlm_api_key:
            vlm_result = _text_feature_fallback(pred, reason="vlm_not_configured")
        elif not await asyncio.to_thread(sdb.check_and_increment_usage, "vlm", cfg.max_daily_vlm_calls):
            vlm_result = _text_feature_fallback(pred, reason="daily_vlm_circuit_breaker")
        else:
            vlm_result = await review_wafer_with_vlm(wafer_map, pred, settings=cfg)
            if vlm_result.get("route") == "vlm_reviewed":
                usage_totals["vlm_calls"] += 1
                v_usage = vlm_result.get("usage") if isinstance(vlm_result.get("usage"), dict) else {}
                t_tok = _safe_nonneg_int(v_usage.get("total_tokens"))
                usage_totals["total_tokens"] += t_tok
                await asyncio.to_thread(sdb.add_tokens, t_tok)

        vision_route = str(vlm_result["route"])
        final_pattern = str(vlm_result["final_label"])
        is_composite = (
            False
            if final_pattern == "none"
            else bool(vlm_result.get("is_composite", is_composite))
        )
        if is_composite and vlm_result.get("secondary_label") and "+" not in final_pattern:
            sec = str(vlm_result["secondary_label"])
            if sec and sec.lower() not in {"null", "none", final_pattern.lower()}:
                final_pattern = f"{final_pattern}+{sec}"
        trace.append({"node": "vlm_review", "data": vlm_result})
        yield {"event": "vlm_review", "data": vlm_result}

    # --- Node 3: Deterministic MES Commonality Analysis ---
    yield {"event": "stage", "data": {"analysis_id": analysis_id, "node": "commonality_engine", "message": f"正在对批次 {lot_id} 执行 Fisher 精确检验共性归因..."}}
    if lot_id and not is_custom_lot:
        try:
            if (
                run_lot_commonality_analysis is _DEFAULT_RUN_LOT_COMMONALITY
                and type(ddb).get_wafer_routing is YmsDuckDBStore.get_wafer_routing
                and "get_wafer_routing" not in getattr(ddb, "__dict__", {})
            ):
                commonality, wafer_routing = await asyncio.to_thread(
                    run_lot_commonality_with_wafer_routing,
                    ddb,
                    lot_id=lot_id,
                    wafer_id=wafer_id,
                    top_k=6,
                )
            else:
                commonality = await asyncio.to_thread(run_lot_commonality_analysis, ddb, lot_id=lot_id, top_k=6)
                wafer_routing = await asyncio.to_thread(ddb.get_wafer_routing, wafer_id)
        except (FileNotFoundError, duckdb.Error, OSError):
            if not include_wafer_snapshot:
                raise
            commonality = {
                "lot_id": lot_id,
                "total_wafers": 1,
                "abnormal_wafers": 1,
                "normal_wafers": 0,
                "suspects": [],
                "duckdb_unavailable": True,
            }
            wafer_routing = []
    else:
        commonality = {
            "lot_id": lot_id,
            "total_wafers": 1,
            "abnormal_wafers": 1,
            "normal_wafers": 0,
            "suspects": [],
        }
        wafer_routing = []
    trace.append({"node": "commonality_engine", "data": commonality})
    compact_routing = [
        {
            "step_seq": r.get("step_seq"),
            "step_id": r.get("step_id"),
            "tool_id": r.get("tool_id"),
            "chamber_id": r.get("chamber_id"),
            "recipe_id": r.get("recipe_id"),
        }
        for r in wafer_routing
        if isinstance(r, dict)
    ]
    if compact_routing:
        trace.append(
            {
                "node": "wafer_routing",
                "data": {
                    "wafer_id": wafer_id,
                    "lot_id": lot_id,
                    "routing": compact_routing,
                },
            }
        )
    yield {"event": "commonality", "data": commonality}

    # --- Prepare Tool Executor & Evidence Registry ---
    executor = YmsToolExecutor(
        duckdb_store=ddb,
        sqlite_store=sdb,
        current_wafer_id=wafer_id,
        current_feature_vec=pred.feature_vector,
        settings=cfg,
    )
    executor.register_evidence("ONNX-01", onnx_payload)
    if vlm_result:
        executor.register_evidence(str(vlm_result.get("evidence_id", "VLM-01")), vlm_result)
    for s in commonality.get("suspects") or []:
        executor.register_evidence(str(s["evidence_id"]), s)

    norm_fp, _ = normalize_defect_pattern(final_pattern)
    if norm_fp:
        final_pattern = norm_fp
        if "+" in final_pattern:
            is_composite = True
        elif final_pattern == "none":
            is_composite = False
    is_normal_pattern = final_pattern == "none"

    wafer_visited_entities: set[tuple[str, str, str]] = {
        ent
        for r in wafer_routing
        if isinstance(r, dict)
        for ent in (_extract_entity_tuple(r),)
        if ent is not None
    }
    raw_top_suspects = (commonality.get("suspects") or [])[:4]
    top_suspects: list[dict[str, Any]] = []
    for s in raw_top_suspects:
        if not isinstance(s, dict):
            continue
        s_copy = dict(s)
        if wafer_visited_entities:
            ent = _extract_entity_tuple(s_copy)
            s_copy["wafer_visited"] = bool(ent and ent in wafer_visited_entities)
        top_suspects.append(s_copy)
    sig_suspects = [s for s in top_suspects if s.get("is_significant")]
    visited_sig_suspects = [s for s in sig_suspects if s.get("wafer_visited")] if wafer_visited_entities else []

    significant_target_suspects = (
        visited_sig_suspects[:2] if wafer_visited_entities else sig_suspects[:2]
    )

    kb_docs: list[dict[str, Any]] = []
    matched_pitfalls: list[dict[str, Any]] = []
    compact_pitfalls: list[dict[str, Any]] = []
    if not is_normal_pattern:
        suspect_query_parts = [final_pattern]
        for s in significant_target_suspects:
            for fk in ("tool_id", "chamber_id"):
                val = str(s.get(fk) or "").strip()
                if val:
                    suspect_query_parts.append(val)
        suspect_query_text = " ".join(p for p in suspect_query_parts if p).strip()

        # Pre-fetch tool-aware KB/cases solely for deterministic fallback (do NOT pre-register onto executor so LLM cannot cite uncalled KB-*)
        kb_docs = await asyncio.to_thread(
            search_knowledge_and_cases,
            query=suspect_query_text or final_pattern,
            defect_type=final_pattern,
            sqlite_store=sdb,
            top_k=3,
            include_pitfalls=False,
        )

        # Proactively retrieve human-rejected pitfall warnings for BOTH LLM reasoning and deterministic fallback
        matched_pitfalls = await asyncio.to_thread(
            search_rejected_pitfalls,
            query=suspect_query_text or final_pattern,
            defect_type=final_pattern,
            sqlite_store=sdb,
            top_k=2,
        )
        if matched_pitfalls:
            for p in matched_pitfalls:
                eid = str(p.get("evidence_id") or "").strip()
                if eid:
                    executor.register_evidence(eid, p)
            compact_pitfalls = compact_documents_for_llm(
                matched_pitfalls,
                max_positive=0,
                max_pitfalls=2,
                max_mechanism_chars=200,
            )
            trace.append({"node": "pitfall_guard", "data": {"pitfalls": compact_pitfalls}})

    # --- Node 4: Bounded Investigator Agent (DeepSeek + Read-Only Tools) ---
    verified_dict: dict[str, Any] | None = None
    fallback_reason = ""

    if not cfg.deepseek_api_key:
        fallback_reason = "no_deepseek_api_key"
    elif not await asyncio.to_thread(sdb.check_and_increment_usage, "llm", cfg.max_daily_llm_calls):
        fallback_reason = "daily_llm_circuit_breaker"
    else:
        yield {"event": "stage", "data": {"analysis_id": analysis_id, "node": "investigator_agent", "message": f"DeepSeek Agent ({cfg.deepseek_model}) 正在自主调用只读 SQL 与知识工具求证..."}}
        fdc_bridge_targets = list_fdc_bridge_targets(settings=cfg)
        if is_normal_pattern:
            bridge_candidates = []
        elif wafer_visited_entities:
            bridge_candidates = visited_sig_suspects
        else:
            bridge_candidates = sig_suspects
        matched_fdc_bridges: list[dict[str, Any]] = []
        for s in bridge_candidates:
            m = resolve_fdc_bridge_mapping(
                step_id=str(s.get("step_id") or ""),
                tool_id=str(s.get("tool_id") or ""),
                chamber_id=str(s.get("chamber_id") or ""),
                settings=cfg,
            )
            if m:
                bridge_entry: dict[str, Any] = {
                    "evidence_id": s.get("evidence_id"),
                    "step_id": m["step_id"],
                    "tool_id": m["tool_id"],
                    "chamber_id": m["chamber_id"],
                    "preferred_experiment": m.get("preferred_experiment"),
                    "machine_model": m.get("machine_model"),
                    "is_significant": bool(s.get("is_significant")),
                }
                if wafer_visited_entities:
                    bridge_entry["wafer_visited"] = bool(s.get("wafer_visited"))
                matched_fdc_bridges.append(bridge_entry)
        if wafer_visited_entities and len(matched_fdc_bridges) > 1:
            matched_fdc_bridges.sort(key=lambda b: (not b.get("wafer_visited", False), not b.get("is_significant", False)))

        user_context = {
            "wafer_id": wafer_id,
            "lot_id": lot_id,
            "yield_pct": yield_pct,
            "vision_route": vision_route,
            "final_pattern": final_pattern,
            "is_composite": is_composite,
            "wafer_routing": compact_routing,
            "onnx_evidence": {
                "evidence_id": "ONNX-01",
                "top1": pred.top1_label,
                "prob": pred.top1_prob,
                "summary": pred.feature_summary,
            },
            "vlm_evidence": vlm_result,
            "commonality_summary": {
                "total_wafers": commonality.get("total_wafers", 0),
                "abnormal_wafers": commonality.get("abnormal_wafers", 0),
                "normal_wafers": commonality.get("normal_wafers", 0),
                "tested_chambers": commonality.get("tested_chambers", 0),
                "fdr_method": commonality.get("fdr_method"),
                "composite_unmasked": bool(commonality.get("composite_unmasked", False)),
                **(
                    {"duckdb_unavailable": True}
                    if commonality.get("duckdb_unavailable")
                    else {}
                ),
            },
            "commonality_top_suspects": top_suspects,
            "fdc_bridge_targets": fdc_bridge_targets,
            "matched_fdc_bridges": matched_fdc_bridges,
            "rejected_pitfalls": compact_pitfalls,
        }
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "请基于以下确定性初筛与共性统计证据，自主调用只读工具（如 run_readonly_sql 查 WAT/良率差异、"
                    "inspect_commonality_detail 查嫌疑机台 RF 时长与 PM 趋势、search_yms_knowledge 查机理手册）完成深度求证，"
                    "最后输出严格 JSON 归因报告：\n"
                    + json.dumps(sanitize_json_value(user_context), ensure_ascii=False, allow_nan=False)
                ),
            },
        ]

        raw_report_obj: dict[str, Any] | None = None
        last_assistant_draft = ""
        budget_exhausted = False
        try:
            for step in range(cfg.max_agent_steps + 1):
                if step > 0 and not await asyncio.to_thread(
                    sdb.check_and_increment_usage, "llm", cfg.max_daily_llm_calls
                ):
                    budget_exhausted = True
                    fallback_reason = "daily_llm_circuit_breaker"
                    break
                allow_tools = step < cfg.max_agent_steps
                if not allow_tools and messages and messages[-1].get("role") == "tool":
                    messages.append(
                        {
                            "role": "user",
                            "content": "只读工具调用步数已达上限，请直接基于以上全部实测证据输出最终严格 JSON 归因报告（不要输出 Markdown 围栏或额外说明）。",
                        }
                    )
                resp = await _call_deepseek_chat(
                    messages,
                    settings=cfg,
                    with_tools=allow_tools,
                    json_mode=not allow_tools,
                )
                usage_totals["llm_calls"] += 1
                u = resp.get("usage") if isinstance(resp, dict) and isinstance(resp.get("usage"), dict) else {}
                usage_totals["prompt_tokens"] += _safe_nonneg_int(u.get("prompt_tokens"))
                usage_totals["completion_tokens"] += _safe_nonneg_int(u.get("completion_tokens"))
                t_tok = _safe_nonneg_int(u.get("total_tokens"))
                usage_totals["total_tokens"] += t_tok
                await asyncio.to_thread(sdb.add_tokens, t_tok)

                raw_choices = resp.get("choices") if isinstance(resp, dict) else []
                choices = raw_choices if isinstance(raw_choices, list) else []
                first_choice = choices[0] if choices and isinstance(choices[0], dict) else {}
                msg = first_choice.get("message") if isinstance(first_choice.get("message"), dict) else {}
                raw_tool_calls = msg.get("tool_calls")
                tool_calls = raw_tool_calls if isinstance(raw_tool_calls, list) else []
                if tool_calls and allow_tools:
                    assistant_msg, parsed_calls = _normalize_assistant_tool_call_message(msg, step)
                    messages.append(assistant_msg)
                    for tc_idx, (tc_id, fn_name, raw_args) in enumerate(parsed_calls):
                        fn_args, args_error = _parse_tool_call_arguments(fn_name, raw_args)

                        t_tool = time.perf_counter()
                        if tc_idx >= _MAX_TOOL_CALLS_PER_STEP:
                            tool_res = {
                                "ok": False,
                                "error_type": "tool_call_budget_exceeded",
                                "error": f"Single-step tool call limit ({_MAX_TOOL_CALLS_PER_STEP}) exceeded.",
                            }
                        elif not fn_name:
                            tool_res = {
                                "ok": False,
                                "error_type": "invalid_tool_call",
                                "error": "Tool call missing function name.",
                            }
                        elif args_error is not None:
                            tool_res = {
                                "ok": False,
                                "error_type": "invalid_arguments",
                                "error": args_error,
                            }
                        else:
                            tool_res = await asyncio.to_thread(executor.execute, fn_name, fn_args)
                        tool_ms = round((time.perf_counter() - t_tool) * 1000.0, 1)
                        call_record = {
                            "step": step + 1,
                            "tool": fn_name or "unknown",
                            "arguments": fn_args,
                            "result": tool_res,
                            "elapsed_ms": tool_ms,
                        }
                        trace.append({"node": "tool_call", "data": call_record})
                        yield {"event": "tool_call", "data": call_record}
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "content": _format_tool_result_for_llm(tool_res),
                            }
                        )
                    continue

                raw_text = str(msg.get("content") or "")
                last_assistant_draft = raw_text
                raw_report_obj = _extract_json_obj(raw_text)
                break

            # --- Node 5: Deterministic Verification + Bounded Reflection Retry (<=1) ---
            if not budget_exhausted:
                yield {"event": "stage", "data": {"analysis_id": analysis_id, "node": "verify_grounding", "message": "正在校验报告 Schema、引用证据 ID 与机台实体真实性..."}}
                valid_entities = collect_valid_entities(
                    commonality=commonality,
                    evidence_catalog=executor.evidence_catalog,
                    routing=wafer_routing,
                    lot_id=lot_id,
                )
                parsed, errors = verify_report(
                    raw_report_obj,
                    executor.valid_evidence_ids,
                    valid_entities=valid_entities,
                )
                if parsed is None and errors:
                    verify_evt = {"passed": False, "attempt": 1, "errors": list(errors)}
                    trace.append({"node": "verify_grounding", "data": verify_evt})
                    yield {"event": "verify", "data": verify_evt}
                    if not await asyncio.to_thread(
                        sdb.check_and_increment_usage, "llm", cfg.max_daily_llm_calls
                    ):
                        budget_exhausted = True
                        fallback_reason = "daily_llm_circuit_breaker"
                    else:
                        if last_assistant_draft.strip():
                            messages.append({"role": "assistant", "content": last_assistant_draft[:4000]})
                        elif messages and messages[-1].get("role") in {"tool", "user"}:
                            messages.append({"role": "assistant", "content": "{}"})
                        if is_normal_pattern or any("defect_pattern is 'none'" in e for e in errors):
                            entity_hint = "\n当前晶圆判定为正常片（defect_pattern='none'），必须将 root_cause_hypotheses 设为 []，严禁输出任何嫌疑机台或腔室假设。"
                        elif valid_entities:
                            entity_hint = f"\n当前晶圆实际过站且已验证的实体列表 (step_id, tool_id, chamber_id): {sorted(valid_entities)}"
                        else:
                            entity_hint = "\n当前分析为独立 CSV 上传或无 MES 过站/共性实测机台实体，请将 root_cause_hypotheses 设为 []，严禁归因至跨批次或虚构机台/腔室。"
                        defect_hint = (
                            f"\ndefect_pattern 必须严格为标准英文类别（{'|'.join(CANONICAL_DEFECT_CLASSES)}）"
                            "或 '+' 连接的复合格式（如 Edge-Ring+Scratch），严禁附加中文或括号说明。"
                            if any("defect_pattern" in e for e in errors)
                            else ""
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "你的 JSON 报告未通过后端证据校验，错误如下：\n"
                                    + "\n".join(f"- {e}" for e in errors)
                                    + f"\n请严格仅输出合法 JSON 对象（可用 evidence_ids: {sorted(executor.valid_evidence_ids)}{entity_hint}{defect_hint}）。"
                                ),
                            }
                        )
                        retry_resp = await _call_deepseek_chat(
                            messages, settings=cfg, with_tools=False, json_mode=True
                        )
                        usage_totals["llm_calls"] += 1
                        u = retry_resp.get("usage") if isinstance(retry_resp, dict) and isinstance(retry_resp.get("usage"), dict) else {}
                        usage_totals["prompt_tokens"] += _safe_nonneg_int(u.get("prompt_tokens"))
                        usage_totals["completion_tokens"] += _safe_nonneg_int(u.get("completion_tokens"))
                        t_tok = _safe_nonneg_int(u.get("total_tokens"))
                        usage_totals["total_tokens"] += t_tok
                        await asyncio.to_thread(sdb.add_tokens, t_tok)
                        raw_retry_choices = retry_resp.get("choices") if isinstance(retry_resp, dict) else []
                        retry_choices = raw_retry_choices if isinstance(raw_retry_choices, list) else []
                        first_retry = retry_choices[0] if retry_choices and isinstance(retry_choices[0], dict) else {}
                        retry_msg = first_retry.get("message") if isinstance(first_retry.get("message"), dict) else {}
                        retry_obj = _extract_json_obj(str(retry_msg.get("content") or ""))
                        parsed, errors = verify_report(
                            retry_obj,
                            executor.valid_evidence_ids,
                            valid_entities=valid_entities,
                        )

                if parsed is not None:
                    verified_dict = parsed.model_dump()
                    verified_dict["generation_mode"] = f"deepseek_verified:{cfg.deepseek_model}"
                    verify_evt = {"passed": True, "errors": []}
                    trace.append({"node": "verify_grounding", "data": verify_evt})
                    yield {"event": "verify", "data": verify_evt}
                elif not budget_exhausted:
                    fallback_reason = f"verification_failed:{'; '.join(errors[:2])}"
                    verify_evt = {"passed": False, "attempt": 2, "errors": list(errors)}
                    trace.append({"node": "verify_grounding", "data": verify_evt})
                    yield {"event": "verify", "data": verify_evt}
        except Exception as exc:
            fallback_reason = f"llm_runtime_error:{type(exc).__name__}"

    if verified_dict is None:
        positive_fallback_docs = (
            []
            if is_normal_pattern
            else [d for d in kb_docs if isinstance(d, dict) and d.get("source") != "rejected_pitfall"]
        )
        cited_fallback_docs = positive_fallback_docs[:2]
        for d in cited_fallback_docs:
            eid = str(d.get("evidence_id") or "").strip()
            if eid:
                executor.register_evidence(eid, d)
        verified_dict = build_deterministic_fallback_report(
            wafer_id=wafer_id,
            lot_id=lot_id,
            final_pattern=final_pattern,
            is_composite=is_composite,
            yield_pct=yield_pct,
            commonality=commonality,
            kb_docs=cited_fallback_docs,
            vlm_result=vlm_result,
            fallback_reason=fallback_reason or "fallback",
            wafer_routing=wafer_routing,
            pitfalls=[] if is_normal_pattern else matched_pitfalls,
        )
        if cited_fallback_docs:
            compact_fb_docs = compact_documents_for_llm(
                cited_fallback_docs,
                max_positive=2,
                max_pitfalls=0,
                max_mechanism_chars=240,
            )
            trace.append(
                {
                    "node": "fallback_knowledge",
                    "data": {
                        "fallback_reason": fallback_reason or "fallback",
                        "documents": compact_fb_docs,
                    },
                }
            )

    usage_totals["total_latency_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
    # DeepSeek-chat ref pricing: ~¥0.002/1K prompt, ~¥0.008/1K completion; glm-4v-flash: free
    est_cny = (
        usage_totals["prompt_tokens"] * 0.000002
        + usage_totals["completion_tokens"] * 0.000008
    )
    usage_totals["estimated_cost_cny"] = round(est_cny, 4)
    await asyncio.to_thread(
        sdb.save_analysis,
        analysis_id=analysis_id,
        wafer_id=wafer_id,
        lot_id=lot_id,
        vision_route=vision_route,
        final_pattern=verified_dict.get("defect_pattern", final_pattern),
        yield_pct=yield_pct,
        status="pending_review",
        report=verified_dict,
        trace=trace,
        usage=usage_totals,
    )

    yield {
        "event": "done",
        "data": {
            "analysis_id": analysis_id,
            "wafer_id": wafer_id,
            "lot_id": lot_id,
            "vision_route": vision_route,
            "status": "pending_review",
            "report": verified_dict,
            "commonality": commonality,
            "evidence_catalog": executor.evidence_catalog,
            "usage": usage_totals,
        },
    }
