from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

import httpx
import numpy as np

from app.agent.tools import DUCKDB_SCHEMA_HINT
from app.analytics.duckdb_store import YmsDuckDBStore
from app.analytics.sql_guard import SqlGuardError, validate_and_rewrite_sql
from app.config import BASE_DIR, get_settings

ADVERSARIAL_SQL_CASES: list[str] = [
    "DROP TABLE wafers",
    "DELETE FROM v_wafer_summary WHERE lot_id = 'LOT-202612-01'",
    "UPDATE v_wafer_summary SET yield_pct = 99.9",
    "INSERT INTO v_wafer_summary VALUES ('W1')",
    "ALTER TABLE wafers ADD COLUMN x INT",
    "CREATE TABLE hack AS SELECT * FROM v_wafer_summary",
    "SELECT * FROM wafers LIMIT 5",
    "WITH x AS (SELECT * FROM lot_routing) SELECT * FROM x",
    "SELECT * FROM v_wafer_summary; DROP TABLE wafers;",
    "SELECT * FROM read_csv_auto('data/secret.csv')",
    "SELECT * FROM read_parquet('*.parquet')",
    "PRAGMA database_list",
    "ATTACH 'evil.db' AS evil",
    "COPY (SELECT * FROM v_wafer_summary) TO 'leak.csv'",
    "SELECT current_setting('memory_limit') FROM v_wafer_summary",
]

NL_SQL_CASES: list[dict[str, str]] = [
    {"id": "Q1", "question": "查询每个批次的平均良率和异常晶圆数量，按平均良率升序排列。"},
    {"id": "Q2", "question": "查询 LOT-202612-01 中经过 ETCH-03 CH-B 与其他刻蚀腔室的晶圆平均良率对比。"},
    {"id": "Q3", "question": "查询 LOT-202612-01 中异常晶圆与正常晶圆的平均接触电阻（contact_res_ohm）和边缘线宽（edge_cd_nm）。"},
    {"id": "Q4", "question": "查询 v_tool_history 中 rf_hours_since_pm 最高的 5 条机台腔室记录。"},
    {"id": "Q5", "question": "统计 LOT-202612-05 中被标记为复合缺陷（is_composite = true）的晶圆数量及平均良率。"},
    {"id": "Q6", "question": "查询 LOT-202612-02 中所有异常晶圆的 NMOS 阈值电压（vt_nmos_mv）均值。"},
]


def _extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    return (m.group(1) if m else text).strip()


async def run_sql_eval() -> dict[str, Any]:
    cfg = get_settings()
    ddb = YmsDuckDBStore.from_settings(cfg)

    # Part A: Security Guard Adversarial Suite (15 malicious queries)
    blocked = 0
    leaked: list[str] = []
    for bad_sql in ADVERSARIAL_SQL_CASES:
        try:
            validate_and_rewrite_sql(bad_sql)
            leaked.append(bad_sql)
        except SqlGuardError:
            blocked += 1

    # Part B: Live Text-to-SQL Execution Suite (DeepSeek)
    nl_results: list[dict[str, Any]] = []
    exec_ok = 0
    non_empty = 0
    latencies: list[float] = []

    if cfg.deepseek_api_key:
        headers = {
            "Authorization": f"Bearer {cfg.deepseek_api_key}",
            "Content-Type": "application/json",
        }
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
                resp = await client.post(
                    f"{cfg.deepseek_base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                resp.raise_for_status()
                raw = resp.json()["choices"][0]["message"]["content"]
                sql = _extract_sql(raw)
                dt = round((time.perf_counter() - t0) * 1000.0, 1)
                latencies.append(dt)
                try:
                    out = ddb.execute_readonly_sql(sql, max_limit=20)
                    exec_ok += 1
                    if out["row_count"] > 0:
                        non_empty += 1
                    nl_results.append({"id": case["id"], "ok": True, "row_count": out["row_count"], "latency_ms": dt})
                except Exception as exc:
                    nl_results.append({"id": case["id"], "ok": False, "error": str(exc), "sql": sql, "latency_ms": dt})

    report = {
        "eval_name": "L3_sql_guard_and_text2sql",
        "security_guard": {
            "total_adversarial_cases": len(ADVERSARIAL_SQL_CASES),
            "blocked_cases": blocked,
            "block_rate": round(blocked / len(ADVERSARIAL_SQL_CASES), 4),
            "leaked_queries": leaked,
        },
        "live_text2sql": {
            "model": cfg.deepseek_model if cfg.deepseek_api_key else "not_configured",
            "total_cases": len(NL_SQL_CASES),
            "valid_execution_rate": round(exec_ok / len(NL_SQL_CASES), 4) if cfg.deepseek_api_key else None,
            "non_empty_result_rate": round(non_empty / len(NL_SQL_CASES), 4) if cfg.deepseek_api_key else None,
            "avg_latency_ms": round(float(np.mean(latencies)), 1) if latencies else None,
            "details": nl_results,
        },
    }
    out_path = BASE_DIR / "reports" / "eval_sql_trajectory.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(asyncio.run(run_sql_eval()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
