from __future__ import annotations

from typing import Any

from app.analytics.duckdb_store import SqlGuardError, YmsDuckDBStore
from app.agent.knowledge import search_knowledge_and_cases
from app.db.sqlite_store import YmsSqliteStore
from app.hub.fdc_client import query_fdc_equipment_sync

DUCKDB_SCHEMA_HINT = """
可用只读 DuckDB 视图（仅允许 SELECT 查询这 4 个视图，严禁写操作或查原表）：
1. v_wafer_summary(wafer_id, lot_id, slot_no, product_code, yield_pct, total_dies, fail_dies, is_abnormal, true_pattern, is_composite, created_date)
2. v_lot_routing(lot_id, wafer_id, step_seq, step_id, tool_id, chamber_id, recipe_id, process_time)
3. v_tool_history(stat_date, step_id, tool_id, chamber_id, processed_wafers, avg_yield_pct, rf_hours_since_pm, pm_event)
4. v_wat_metrics(wafer_id, lot_id, vt_nmos_mv, contact_res_ohm, gate_ox_bdv_v, edge_cd_nm)
""".strip()

TOOL_SCHEMAS: list[dict[str, Any]] = [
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
                "当共性归因指向刻蚀机台（如 ETCH_MAIN / ETCH-03 / CH-B）时强烈建议调用以形成 YMS↔FDC 跨系统闭环证据（FDC-01）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string", "description": "工序名，如 ETCH_MAIN"},
                    "tool_id": {"type": "string", "description": "机台名，如 ETCH-03"},
                    "chamber_id": {"type": "string", "description": "腔室名，如 CH-B"},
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
    ) -> None:
        self.duckdb_store = duckdb_store
        self.sqlite_store = sqlite_store
        self.current_wafer_id = current_wafer_id
        self.current_feature_vec = current_feature_vec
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
        if tool_name == "run_readonly_sql":
            sql = str(arguments.get("sql") or "")
            purpose = str(arguments.get("purpose") or "")
            try:
                res = self.duckdb_store.execute_readonly_sql(sql, max_limit=20)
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
            except Exception as exc:
                return {"ok": False, "error_type": "sql_execution_error", "error": str(exc)}

        if tool_name == "inspect_commonality_detail":
            step_id = str(arguments.get("step_id") or "").strip()
            tool_id = str(arguments.get("tool_id") or "").strip()
            rows = self.duckdb_store.get_tool_history(step_id, tool_id)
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
            top_k = max(1, min(int(arguments.get("top_k") or 5), 8))
            matches = self.duckdb_store.find_similar_wafers(
                self.current_feature_vec,
                exclude_wafer_id=self.current_wafer_id,
                top_k=top_k,
            )
            self.sim_counter += 1
            eid = f"SIM-{self.sim_counter:02d}"
            out = {"ok": True, "evidence_id": eid, "matches": matches}
            self.register_evidence(eid, out)
            return out

        if tool_name == "search_yms_knowledge":
            query = str(arguments.get("query") or "")
            defect_type = str(arguments.get("defect_type") or "")
            docs = search_knowledge_and_cases(
                query=query,
                defect_type=defect_type,
                sqlite_store=self.sqlite_store,
                top_k=4,
            )
            for d in docs:
                self.register_evidence(d["evidence_id"], d)
            return {"ok": True, "documents": docs}

        if tool_name == "query_fdc_equipment_health":
            step_id = str(arguments.get("step_id") or "").strip()
            tool_id = str(arguments.get("tool_id") or "").strip()
            chamber_id = str(arguments.get("chamber_id") or "").strip()
            fdc_res = query_fdc_equipment_sync(step_id=step_id, tool_id=tool_id, chamber_id=chamber_id)
            if fdc_res.get("connected"):
                self.fdc_counter += 1
                eid = f"FDC-{self.fdc_counter:02d}"
                fdc_res["evidence_id"] = eid
                self.register_evidence(eid, fdc_res)
            return {"ok": True, **fdc_res}

        return {"ok": False, "error_type": "unknown_tool", "error": f"Tool '{tool_name}' is not allowed."}
