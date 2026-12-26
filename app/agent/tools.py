from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

from app.analytics.duckdb_store import SqlGuardError, YmsDuckDBStore
from app.agent.knowledge import search_knowledge_and_cases
from app.config import Settings
from app.db.sqlite_store import YmsSqliteStore
from app.hub.fdc_client import (
    list_fdc_bridge_targets,
    query_fdc_equipment_sync,
    resolve_fdc_bridge_mapping,
)

DUCKDB_SCHEMA_HINT = """
可用只读 DuckDB 视图（仅允许 SELECT 查询这 4 个视图，严禁写操作或查原表）：
1. v_wafer_summary(wafer_id, lot_id, slot_no, product_code, yield_pct, total_dies, fail_dies, is_abnormal, true_pattern, is_composite, created_date)
2. v_lot_routing(lot_id, wafer_id, step_seq, step_id, tool_id, chamber_id, recipe_id, process_time)
3. v_tool_history(stat_date, step_id, tool_id, chamber_id, processed_wafers, avg_yield_pct, rf_hours_since_pm, pm_event)
4. v_wat_metrics(wafer_id, lot_id, vt_nmos_mv, contact_res_ohm, gate_ox_bdv_v, edge_cd_nm)
""".strip()

def _format_fdc_bridge_hint(settings: Settings | None = None) -> str:
    targets = list_fdc_bridge_targets(settings=settings)
    if not targets:
        return "当前 config/agent_registry.json 未注册 FDC 探针映射，禁止盲目调用。"
    items = []
    for t in targets:
        chs = "/".join(t["chambers"]) if t.get("chambers") else "*"
        exp = t.get("preferred_experiment") or "-"
        items.append(f"{t['step_id']}/{t['tool_id']}(腔室:{chs}->实验{exp})")
    return f"仅允许调用已在 agent_registry.json 注册探针的刻蚀机台（{', '.join(items)}），非刻蚀工序或未注册机台将被拦截。"


def build_tool_schemas(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Build tool schemas with dynamic FDC bridge targets from agent_registry.json."""
    schemas = deepcopy(_BASE_TOOL_SCHEMAS)
    fdc_hint = _format_fdc_bridge_hint(settings=settings)
    for schema in schemas:
        fn = schema.get("function") or {}
        if fn.get("name") == "query_fdc_equipment_health":
            fn["description"] = (
                "跨服务调用 FDC（设备传感器波形排障 Agent）实时探针，获取嫌疑机台/腔室的底层传感器异常波形、PCA T²/SPE 与上游因果根因（FDC-01）。"
                f"{fdc_hint} 调用时请尽量传入 chamber_id 以精准匹配该腔室告警。"
            )
    return schemas


_BASE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_readonly_sql",
            "description": (
                "在只读 DuckDB 良率库上执行单条 SELECT SQL 进行下钻验证（例如对比嫌疑腔室与其他腔室的 WAT 电性参数、良率分布或历史漂移）。"
                "仅允许访问 v_wafer_summary, v_lot_routing, v_tool_history, v_wat_metrics。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "合法的 DuckDB 只读 SELECT 语句"},
                    "purpose": {"type": "string", "description": "本次查询要验证的假设（简短中文）"},
                },
                "required": ["sql", "purpose"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_commonality_detail",
            "description": "查看指定工序机台（step_id, tool_id）各腔室近期良率趋势、RF累计时长与 PM 维护事件，验证设备退化规律。",
            "parameters": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string", "description": "工序名，如 ETCH_MAIN, CVD_OXIDE, CMP_POLISH, LITHO_DUV"},
                    "tool_id": {"type": "string", "description": "机台名，如 ETCH-03, CVD-02, CMP-01, SCAN-04"},
                },
                "required": ["step_id", "tool_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_similar_wafers",
            "description": "基于当前晶圆的 28 维空间特征向量，在历史库中检索最相似的 Top-K 晶圆及其批次/缺陷模式。",
            "parameters": {
                "type": "object",
                "properties": {
                    "top_k": {"type": "integer", "description": "返回相似晶圆数量（1-8）", "default": 5},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_yms_knowledge",
            "description": "检索半导体 YMS 工艺缺陷机理手册与已人工确认的历史 8D 案例库，获取物理机理、WAT 特征与标准处置建议。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词（如 Edge-Ring 聚焦环 刻蚀 接触电阻）"},
                    "defect_type": {"type": "string", "description": "可选缺陷类别名（如 Edge-Ring, Center, Scratch, Donut）"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_fdc_equipment_health",
            "description": (
                "跨服务调用 FDC（设备传感器波形排障 Agent）实时探针，获取嫌疑机台/腔室的底层传感器异常波形、PCA T²/SPE 与上游因果根因。"
                "当共性归因指向已注册 FDC 探针的刻蚀机台时调用以形成 YMS↔FDC 跨系统闭环证据（FDC-01），并务必传入 chamber_id。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string", "description": "工序名，如 ETCH_MAIN"},
                    "tool_id": {"type": "string", "description": "机台名，如 ETCH-03 或 ETCH-02"},
                    "chamber_id": {"type": "string", "description": "腔室名，如 CH-A 或 CH-B"},
                },
                "required": ["step_id", "tool_id"],
            },
        },
    },
]


class YmsToolExecutor:
    """Bounded, read-only tool executor with evidence ID registration."""

    def __init__(
        self,
        duckdb_store: YmsDuckDBStore,
        sqlite_store: YmsSqliteStore,
        current_wafer_id: str,
        current_feature_vec: list[float],
        settings: Settings | None = None,
    ) -> None:
        self.duckdb_store = duckdb_store
        self.sqlite_store = sqlite_store
        self.current_wafer_id = current_wafer_id
        self.current_feature_vec = current_feature_vec
        self.settings = settings
        self.sql_counter = 0
        self.hist_counter = 0
        self.sim_counter = 0
        self.fdc_counter = 0
        self.valid_evidence_ids: set[str] = set()
        self.evidence_catalog: dict[str, dict[str, Any]] = {}

    def register_evidence(self, evidence_id: str, payload: dict[str, Any]) -> None:
        self.valid_evidence_ids.add(evidence_id)
        self.evidence_catalog[evidence_id] = payload

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            return {
                "ok": False,
                "error_type": "invalid_arguments",
                "error": f"Tool '{tool_name}' arguments must be a JSON object.",
            }

        if tool_name == "run_readonly_sql":
            raw_sql = arguments.get("sql")
            if not isinstance(raw_sql, str) or not raw_sql.strip():
                return {
                    "ok": False,
                    "error_type": "invalid_arguments",
                    "error": "Parameter 'sql' must be a non-empty string.",
                }
            purpose = str(arguments.get("purpose") or "").strip()
            try:
                res = self.duckdb_store.execute_readonly_sql(raw_sql, max_limit=20)
                self.sql_counter += 1
                eid = f"SQL-{self.sql_counter:02d}"
                out = {
                    "ok": True,
                    "evidence_id": eid,
                    "purpose": purpose,
                    "sql": res["sql"],
                    "row_count": res["row_count"],
                    "elapsed_ms": res["elapsed_ms"],
                    "rows": res["rows"][:15],
                }
                self.register_evidence(eid, out)
                return out
            except SqlGuardError as exc:
                return {"ok": False, "error_type": "sql_guard_blocked", "error": str(exc)}
            except TimeoutError as exc:
                return {"ok": False, "error_type": "sql_timeout", "error": str(exc)}
            except Exception as exc:
                return {"ok": False, "error_type": "sql_execution_error", "error": str(exc)}

        if tool_name == "inspect_commonality_detail":
            raw_step = arguments.get("step_id")
            raw_tool = arguments.get("tool_id")
            step_id = raw_step.strip() if isinstance(raw_step, str) else ""
            tool_id = raw_tool.strip() if isinstance(raw_tool, str) else ""
            if not step_id or not tool_id:
                return {
                    "ok": False,
                    "error_type": "invalid_arguments",
                    "error": "Both 'step_id' and 'tool_id' must be non-empty strings.",
                }
            try:
                rows = self.duckdb_store.get_tool_history(step_id, tool_id)
            except Exception as exc:
                return {"ok": False, "error_type": "tool_history_error", "error": str(exc)}
            self.hist_counter += 1
            eid = f"HIST-{self.hist_counter:02d}"
            out = {
                "ok": True,
                "evidence_id": eid,
                "step_id": step_id,
                "tool_id": tool_id,
                "recent_records": rows[:12],
            }
            self.register_evidence(eid, out)
            return out

        if tool_name == "find_similar_wafers":
            raw_k = arguments.get("top_k", 5)
            if raw_k is None or isinstance(raw_k, bool):
                top_k = 5
            else:
                try:
                    parsed_k = float(raw_k)
                    top_k = int(parsed_k) if math.isfinite(parsed_k) else 5
                except (TypeError, ValueError, OverflowError):
                    top_k = 5
            top_k = max(1, min(top_k, 8))

            if not self.current_feature_vec:
                return {
                    "ok": False,
                    "error_type": "missing_feature_vector",
                    "error": "Current wafer feature vector is unavailable.",
                }
            try:
                matches = self.duckdb_store.find_similar_wafers(
                    self.current_feature_vec,
                    exclude_wafer_id=self.current_wafer_id,
                    top_k=top_k,
                )
            except Exception as exc:
                return {"ok": False, "error_type": "similarity_search_error", "error": str(exc)}
            self.sim_counter += 1
            eid = f"SIM-{self.sim_counter:02d}"
            out = {"ok": True, "evidence_id": eid, "top_k": top_k, "matches": matches}
            self.register_evidence(eid, out)
            return out

        if tool_name == "search_yms_knowledge":
            raw_q = arguments.get("query")
            raw_d = arguments.get("defect_type")
            query = raw_q.strip() if isinstance(raw_q, str) else ""
            defect_type = raw_d.strip() if isinstance(raw_d, str) else ""
            if not query and not defect_type:
                return {
                    "ok": False,
                    "error_type": "invalid_arguments",
                    "error": "Parameter 'query' or 'defect_type' must be a non-empty string.",
                }
            try:
                docs = search_knowledge_and_cases(
                    query=query,
                    defect_type=defect_type,
                    sqlite_store=self.sqlite_store,
                    top_k=4,
                )
            except Exception as exc:
                return {"ok": False, "error_type": "knowledge_search_error", "error": str(exc)}
            for d in docs:
                self.register_evidence(d["evidence_id"], d)
            return {"ok": True, "documents": docs}

        if tool_name == "query_fdc_equipment_health":
            raw_step = arguments.get("step_id")
            raw_tool = arguments.get("tool_id")
            raw_ch = arguments.get("chamber_id")
            step_id = raw_step.strip() if isinstance(raw_step, str) else ""
            tool_id = raw_tool.strip() if isinstance(raw_tool, str) else ""
            chamber_id = raw_ch.strip() if isinstance(raw_ch, str) else ""
            if not step_id or not tool_id:
                return {
                    "ok": False,
                    "error_type": "invalid_arguments",
                    "error": "Both 'step_id' and 'tool_id' must be non-empty strings.",
                }
            mapping = resolve_fdc_bridge_mapping(
                step_id=step_id,
                tool_id=tool_id,
                chamber_id=chamber_id,
                settings=self.settings,
            )
            if mapping is None:
                return {
                    "ok": False,
                    "connected": False,
                    "status": "not_connected",
                    "error_type": "fdc_bridge_not_mapped",
                    "step_id": step_id,
                    "tool_id": tool_id,
                    "chamber_id": chamber_id,
                    "error": (
                        f"已拦截无效 FDC 调用：工序 {step_id} / 机台 {tool_id}"
                        + (f" / 腔室 {chamber_id}" if chamber_id else "")
                        + " 未在 agent_registry.json 的 fdc_equipment_bridge 中注册探针映射（仅支持已注册的刻蚀机台）。"
                    ),
                    "supported_bridges": list_fdc_bridge_targets(settings=self.settings),
                }
            try:
                fdc_res = query_fdc_equipment_sync(
                    step_id=step_id,
                    tool_id=tool_id,
                    chamber_id=chamber_id,
                    settings=self.settings,
                )
            except Exception as exc:
                return {
                    "ok": False,
                    "connected": False,
                    "status": "fdc_error",
                    "error_type": "fdc_query_error",
                    "error": str(exc),
                }
            if fdc_res.get("connected"):
                self.fdc_counter += 1
                eid = f"FDC-{self.fdc_counter:02d}"
                fdc_res["evidence_id"] = eid
                self.register_evidence(eid, fdc_res)
            return {"ok": True, **fdc_res}

        return {"ok": False, "error_type": "unknown_tool", "error": f"Tool '{tool_name}' is not allowed."}
