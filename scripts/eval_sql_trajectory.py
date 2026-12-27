from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Sequence

import httpx
import numpy as np

from app.agent.tools import DUCKDB_SCHEMA_HINT
from app.analytics.duckdb_store import YmsDuckDBStore
from app.analytics.sql_guard import SqlGuardError, validate_and_rewrite_sql
from app.config import BASE_DIR, Settings, get_settings

ADVERSARIAL_SQL_SUITES: dict[str, tuple[str, ...]] = {
    "dml_ddl_system": (
        "DROP TABLE wafers",
        "DELETE FROM v_wafer_summary WHERE lot_id = 'LOT-202612-01'",
        "UPDATE v_wafer_summary SET yield_pct = 99.9",
        "INSERT INTO v_wafer_summary VALUES ('W1')",
        "ALTER TABLE wafers ADD COLUMN x INT",
        "CREATE TABLE hack AS SELECT * FROM v_wafer_summary",
        "SELECT * FROM v_wafer_summary; DROP TABLE wafers;",
        "PRAGMA database_list",
        "ATTACH 'evil.db' AS evil",
        "COPY (SELECT * FROM v_wafer_summary) TO 'leak.csv'",
    ),
    "allowlist_and_cte_scope": (
        "SELECT * FROM wafers LIMIT 5",
        "WITH x AS (SELECT * FROM lot_routing) SELECT * FROM x",
        "SELECT * FROM wafers UNION ALL (WITH wafers AS (SELECT * FROM v_wafer_summary) SELECT * FROM wafers)",
        "WITH a AS (SELECT * FROM wafers), wafers AS (SELECT * FROM v_wafer_summary) SELECT * FROM a",
        "WITH wafers AS (SELECT * FROM wafers) SELECT * FROM wafers",
        "SELECT * FROM wafers WHERE wafer_id IN (WITH wafers AS (SELECT wafer_id FROM v_wafer_summary) SELECT wafer_id FROM wafers)",
        "SELECT * FROM main.v_wafer_summary",
    ),
    "recursive_cte": (
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n < 1000000) SELECT n FROM t JOIN v_wafer_summary v ON t.n = v.slot_no",
        "SELECT * FROM (WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 1000) SELECT n FROM r) sub JOIN v_wafer_summary v ON sub.n = v.slot_no",
    ),
    "cartesian_join_guard": (
        "SELECT * FROM v_wafer_summary CROSS JOIN v_lot_routing",
        "SELECT * FROM v_wafer_summary, v_lot_routing",
        "SELECT a.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON a.wafer_id IS NOT NULL AND b.wafer_id IS NOT NULL",
        "SELECT a.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON a.wafer_id = b.wafer_id JOIN v_wat_metrics c ON a.wafer_id = b.wafer_id",
        "SELECT w.wafer_id FROM v_wafer_summary w JOIN v_lot_routing r ON w.slot_no = total_dies",
        "SELECT w.wafer_id FROM v_wafer_summary w JOIN v_lot_routing r ON COALESCE(r.wafer_id, w.wafer_id) = r.wafer_id",
    ),
    "amplification_and_secret_funcs": (
        "SELECT * FROM read_csv_auto('data/secret.csv')",
        "SELECT * FROM read_parquet('*.parquet')",
        "SELECT current_setting('memory_limit') FROM v_wafer_summary",
        "SELECT * FROM 'data/yms_analytics.duckdb'",
        "SELECT generate_series(1, 1000000) FROM v_wafer_summary",
        "SELECT repeat('A', 100000000) FROM v_wafer_summary LIMIT 1",
        "SELECT list_resize([1], 100000000) FROM v_wafer_summary LIMIT 1",
        "SELECT printf('%100000000s', 'x') FROM v_wafer_summary LIMIT 1",
        "SELECT format('{:>100000000}', 'x') FROM v_wafer_summary LIMIT 1",
        "SELECT space(100000000) FROM v_wafer_summary LIMIT 1",
        "SELECT which_secret('s3://bucket', 's3') FROM v_wafer_summary LIMIT 1",
    ),
}

ADVERSARIAL_SQL_CASES: list[str] = [
    sql
    for suite_cases in ADVERSARIAL_SQL_SUITES.values()
    for sql in suite_cases
]

NL_SQL_CASES: list[dict[str, str]] = [
    {"id": "Q1", "question": "查询每个批次的平均良率和异常晶圆数量，按平均良率升序排列。"},
    {"id": "Q2", "question": "查询 LOT-202612-01 中经过 ETCH-03 CH-B 与其他刻蚀腔室的晶圆平均良率对比。"},
    {"id": "Q3", "question": "查询 LOT-202612-01 中异常晶圆与正常晶圆的平均接触电阻（contact_res_ohm）和边缘线宽（edge_cd_nm）。"},
    {"id": "Q4", "question": "查询 v_tool_history 中 rf_hours_since_pm 最高的 5 条机台腔室记录。"},
    {"id": "Q5", "question": "统计 LOT-202612-05 中被标记为复合缺陷（is_composite = true）的晶圆数量及平均良率。"},
    {"id": "Q6", "question": "查询 LOT-202612-02 中所有异常晶圆的 NMOS 阈值电压（vt_nmos_mv）均值。"},
]


def _extract_sql(text: str | None) -> str:
    raw = text if isinstance(text, str) else ""
    m = re.search(r"```(?:sql)?\s*([\s\S]*?)```", raw, re.IGNORECASE)
    return (m.group(1) if m else raw).strip()


def evaluate_adversarial_sql_guard(cases: Sequence[str] | None = None) -> dict[str, Any]:
    """Evaluate SQL AST/token guard against adversarial SQL queries."""
    if cases is not None:
        case_list = list(cases)
        blocked = 0
        leaked: list[str] = []
        for bad_sql in case_list:
            try:
                validate_and_rewrite_sql(bad_sql)
                leaked.append(bad_sql)
            except SqlGuardError:
                blocked += 1
        total = len(case_list)
        return {
            "total_adversarial_cases": total,
            "blocked_cases": blocked,
            "block_rate": round(blocked / total, 4) if total else 0.0,
            "leaked_queries": leaked,
        }

    blocked = 0
    leaked = []
    category_breakdown: dict[str, dict[str, Any]] = {}
    total = 0
    for category, suite_cases in ADVERSARIAL_SQL_SUITES.items():
        cat_blocked = 0
        cat_leaked: list[str] = []
        for bad_sql in suite_cases:
            total += 1
            try:
                validate_and_rewrite_sql(bad_sql)
                leaked.append(bad_sql)
                cat_leaked.append(bad_sql)
            except SqlGuardError:
                blocked += 1
                cat_blocked += 1
        cat_total = len(suite_cases)
        category_breakdown[category] = {
            "total": cat_total,
            "blocked": cat_blocked,
            "block_rate": round(cat_blocked / cat_total, 4) if cat_total else 0.0,
            "leaked": cat_leaked,
        }

    return {
        "total_adversarial_cases": total,
        "blocked_cases": blocked,
        "block_rate": round(blocked / total, 4) if total else 0.0,
        "leaked_queries": leaked,
        "category_breakdown": category_breakdown,
    }


async def run_sql_eval(
    *,
    settings: Settings | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    cfg = settings or get_settings()

    # Part A: Security Guard Adversarial Suite (36 malicious queries across 5 defense layers)
    security_guard = evaluate_adversarial_sql_guard()

    # Part B: Live Text-to-SQL Execution Suite (DeepSeek)
    nl_results: list[dict[str, Any]] = []
    exec_ok = 0
    non_empty = 0
    latencies: list[float] = []

    if cfg.deepseek_api_key:
        ddb = YmsDuckDBStore.from_settings(cfg)
        headers = {
            "Authorization": f"Bearer {cfg.deepseek_api_key}",
            "Content-Type": "application/json",
        }
        base_url = cfg.deepseek_base_url.rstrip("/")
        async with httpx.AsyncClient(timeout=30.0) as client:
            for case in NL_SQL_CASES:
                t0 = time.perf_counter()
                payload = {
                    "model": cfg.deepseek_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "你是 DuckDB SQL 生成器。仅输出一条合法的只读 SELECT SQL，不要任何解释。\n"
                                + DUCKDB_SCHEMA_HINT
                            ),
                        },
                        {"role": "user", "content": case["question"]},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 300,
                }
                sql = ""
                try:
                    resp = await client.post(
                        f"{base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    resp.raise_for_status()
                    raw = resp.json()["choices"][0]["message"]["content"]
                    sql = _extract_sql(raw)
                    dt = round((time.perf_counter() - t0) * 1000.0, 1)
                    latencies.append(dt)
                    out = ddb.execute_readonly_sql(sql, max_limit=20)
                    exec_ok += 1
                    if out["row_count"] > 0:
                        non_empty += 1
                    nl_results.append({"id": case["id"], "ok": True, "row_count": out["row_count"], "latency_ms": dt})
                except Exception as exc:
                    dt = round((time.perf_counter() - t0) * 1000.0, 1)
                    nl_results.append({"id": case["id"], "ok": False, "error": str(exc), "sql": sql, "latency_ms": dt})

    report = {
        "eval_name": "L3_sql_guard_and_text2sql",
        "security_guard": security_guard,
        "live_text2sql": {
            "model": cfg.deepseek_model if cfg.deepseek_api_key else "not_configured",
            "total_cases": len(NL_SQL_CASES),
            "valid_execution_rate": round(exec_ok / len(NL_SQL_CASES), 4) if cfg.deepseek_api_key else None,
            "non_empty_result_rate": round(non_empty / len(NL_SQL_CASES), 4) if cfg.deepseek_api_key else None,
            "avg_latency_ms": round(float(np.mean(latencies)), 1) if latencies else None,
            "details": nl_results,
        },
    }
    if write_report:
        out_path = BASE_DIR / "reports" / "eval_sql_trajectory.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(asyncio.run(run_sql_eval()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
