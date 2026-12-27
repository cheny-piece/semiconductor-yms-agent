from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.agent import graph as graph_mod
from app.agent import tools as tools_mod
from app.agent.tools import YmsToolExecutor
from app.analytics.duckdb_store import YmsDuckDBStore
from app.analytics.sql_guard import SqlGuardError, validate_and_rewrite_sql
from app.config import BASE_DIR
import app.main as main_mod
from app.db.sqlite_store import YmsSqliteStore
from app.main import app
from app.vision.onnx_infer import VisionPrediction
from app.vision import vlm_reviewer


def test_query_param_lower_bounds_rejected() -> None:
    client = TestClient(app)
    assert client.get("/api/yms/analyses?limit=-1").status_code == 422
    assert client.get("/api/yms/analyses?limit=0").status_code == 422
    assert client.get("/api/yms/knowledge/search?top_k=-1").status_code == 422
    assert client.get("/api/yms/knowledge/search?top_k=0").status_code == 422

    ok_resp = client.get("/api/yms/knowledge/search?top_k=3")
    assert ok_resp.status_code == 200
    assert len(ok_resp.json()["results"]) == 3


def test_vlm_reviewer_sanitizes_dirty_fields(monkeypatch) -> None:
    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "final_label": "Edge-Ring",
                                    "is_composite": "false",
                                    "secondary_label": "无",
                                    "visual_observation": "边缘环形失效",
                                    "confidence": "high",
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
                "usage": {"total_tokens": 42},
            }

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            return _FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(
        vlm_reviewer,
        "get_settings",
        lambda: SimpleNamespace(
            vision_vlm_enabled=True,
            vlm_api_key="test-key",
            vlm_base_url="https://example.invalid/v1",
            vlm_model="glm-4v-flash",
        ),
    )

    pred = VisionPrediction(
        top1_label="Edge-Ring",
        top1_prob=0.84,
        top2_label="Scratch",
        top2_prob=0.10,
        margin=0.74,
        probabilities={"Edge-Ring": 0.84, "Scratch": 0.10},
        needs_vlm_review=True,
        vlm_trigger_reasons=["low_confidence"],
        inference_ms=1.5,
        feature_summary={
            "radial_ring_fail_rates": [0.02, 0.03, 0.05, 0.12, 0.78],
            "edge_coverage_ratio": 0.85,
            "scratch_line_peak": 0.12,
            "composite_score": 0.20,
        },
        feature_vector=[0.0] * 48,
    )

    wafer = np.ones((26, 26), dtype=np.int32)
    res = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wafer, pred))
    assert res["route"] == "vlm_reviewed"
    assert res["final_label"] == "Edge-Ring"
    assert res["secondary_label"] is None
    assert res["is_composite"] is False
    assert abs(res["confidence"] - 0.84) < 1e-6


def test_fdc_proxy_blocks_admin_and_unsafe_paths_without_upstream_call(monkeypatch) -> None:
    upstream_calls: list[tuple[str, str, dict]] = []

    class _FakeResp:
        def __init__(self) -> None:
            self.status_code = 200
            self.headers = {"content-type": "application/json"}
            self.content = b'{"ok": true}'

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def request(self, method: str, url: str, headers=None, content=None):
            upstream_calls.append((method, url, dict(headers or {})))
            return _FakeResp()

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            fdc_base_url="http://fdc.invalid:8001",
            fdc_admin_api_key="super-secret-admin-key",
        ),
    )

    client = TestClient(app)

    # Blocked admin/deletion/traversal requests must return 403 and NEVER hit upstream
    blocked = [
        ("DELETE", "/fdc-proxy/api/knowledge/chunks/doc-01"),
        ("POST", "/fdc-proxy/api/knowledge/chunks"),
        ("POST", "/fdc-proxy/api/knowledge/ingest"),
        ("POST", "/fdc-proxy/api/knowledge/history/snap1/restore"),
        ("GET", "/fdc-proxy/api/audit/backup"),
        ("DELETE", "/fdc-proxy/api/analyses/A-123"),
        ("POST", "/fdc-proxy/api/analyses/A-123/export"),
        ("DELETE", "/fdc-proxy/api/analyses/A-123/export"),
        ("GET", "/fdc-proxy/api/analyses/../settings/export"),
        ("PATCH", "/fdc-proxy/api/settings"),
        ("GET", "/fdc-proxy"),
        ("GET", "/fdc-proxy/api/wafers/%2e%2e/knowledge/chunks"),
    ]
    for method, path in blocked:
        resp = client.request(method, path)
        assert resp.status_code == 403, f"Expected 403 for {method} {path}, got {resp.status_code}"
    assert upstream_calls == []

    # Allowed read/workflow routes succeed and NEVER inject fdc_admin_api_key (and strip client x-api-key)
    allowed_no_admin = [
        ("GET", "/fdc-proxy/api/alarms"),
        ("GET", "/fdc-proxy/api/wafers/l3120"),
        ("GET", "/fdc-proxy/api/wafers/l3120/channel?var=Pressure"),
        ("GET", "/fdc-proxy/api/knowledge/search?q=Pressure"),
        ("GET", "/fdc-proxy/api/analyses/A-123/export?format=md"),
        ("POST", "/fdc-proxy/api/analyses/A-123/promote-case"),
    ]
    for method, path in allowed_no_admin:
        resp = client.request(method, path, headers={"X-API-Key": "attacker-spoof"})
        assert resp.status_code == 200
        _, fwd_url, fwd_headers = upstream_calls[-1]
        assert not any(k.lower() == "x-api-key" for k in fwd_headers)
        if path.endswith("/export?format=md"):
            assert fwd_url == "http://fdc.invalid:8001/api/analyses/A-123/export?format=md"

    # Only PUT /fdc-proxy/api/settings attaches the configured admin key
    put_resp = client.put("/fdc-proxy/api/settings", json={"z_threshold": 5.5})
    assert put_resp.status_code == 200
    assert upstream_calls[-1][0] == "PUT"
    assert upstream_calls[-1][2].get("X-API-Key") == "super-secret-admin-key"

    # Also verify hub revoke/restore reject traversal chunk_ids
    assert client.post("/api/hub/fdc/cases/doc-01/revoke", json={"reason": "test"}).status_code == 400
    assert client.post("/api/hub/fdc/cases/case-foo..bar/restore").status_code == 400


def test_sqlite_check_and_increment_usage_is_atomic_under_concurrency(tmp_path) -> None:
    db_path = tmp_path / "concurrent_usage.db"
    store = YmsSqliteStore(db_path)

    # Boundary: max_limit <= 0 always denies without incrementing
    assert store.check_and_increment_usage("llm", max_limit=0) is False

    def _attempt(_idx: int) -> bool:
        worker_store = YmsSqliteStore(db_path)
        return worker_store.check_and_increment_usage("llm", max_limit=5, tokens=10)

    with ThreadPoolExecutor(max_workers=12) as pool:
        outcomes = list(pool.map(_attempt, range(16)))

    assert outcomes.count(True) == 5
    assert outcomes.count(False) == 11

    # Write -> Read-back verification in SQLite
    today = date.today().isoformat()
    with store._connect() as conn:
        row = conn.execute(
            "SELECT llm_calls, vlm_calls, total_tokens FROM daily_usage WHERE usage_date = ?",
            (today,),
        ).fetchone()
    assert row is not None
    assert int(row["llm_calls"]) == 5
    assert int(row["vlm_calls"]) == 0
    assert int(row["total_tokens"]) == 50


@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT generate_series(1, 1000000) FROM v_wafer_summary",
        "SELECT * FROM v_wafer_summary, generate_series(1, 1000000) AS g(i)",
        "SELECT * FROM v_wafer_summary CROSS JOIN range(1, 1000000) AS r(i)",
        "SELECT range(1, 1000000) FROM v_wafer_summary",
        "SELECT UNNEST(range(1, 1000)) FROM v_wafer_summary",
        "SELECT repeat('A', 10000000) FROM v_wafer_summary",
        "WITH g AS (SELECT * FROM generate_series(1, 100)) SELECT v.* FROM v_wafer_summary v, g",
        "SELECT * FROM v_wafer_summary WHERE slot_no IN (SELECT * FROM range(1, 100000))",
        "SELECT * FROM duckdb_tables() JOIN v_wafer_summary ON true",
        "SELECT getenv('DEEPSEEK_API_KEY') FROM v_wafer_summary",
    ],
)
def test_sql_guard_blocks_sequence_generators_and_metadata_functions(bad_sql: str) -> None:
    with pytest.raises(SqlGuardError):
        validate_and_rewrite_sql(bad_sql)


def test_sql_guard_non_string_and_duckdb_memory_limit_256mb() -> None:
    with pytest.raises(SqlGuardError):
        validate_and_rewrite_sql(None)  # type: ignore[arg-type]
    with pytest.raises(SqlGuardError):
        validate_and_rewrite_sql(123)  # type: ignore[arg-type]

    # Window RANGE frame keyword must still be permitted (not confused with range() function)
    ok_win = validate_and_rewrite_sql(
        "SELECT wafer_id, AVG(yield_pct) OVER (ORDER BY slot_no RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_y FROM v_wafer_summary"
    )
    assert "v_wafer_summary" in ok_win.referenced_views

    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    with ddb._connect() as conn:
        mem_setting = conn.execute("SELECT current_setting('memory_limit')").fetchone()[0]
    # DuckDB reports 256MB as ~244.1 MiB or 256 MiB / 256MB depending on binary/decimal units
    assert any(tok in str(mem_setting) for tok in ("244.1 MiB", "256.0 MiB", "256MB", "256 MiB")), mem_setting

    # Boundary: empty / NaN / mismatched feature_vec and top_k <= 0 must return [] safely
    assert ddb.find_similar_wafers([]) == []
    assert ddb.find_similar_wafers(None) == []  # type: ignore[arg-type]
    assert ddb.find_similar_wafers([float("nan")] * 28) == []
    assert ddb.find_similar_wafers([1.0] * 28, top_k=0) == []
    assert ddb.get_tool_history("", "") == []


def test_tool_executor_input_tolerance_and_exception_fallbacks(tmp_path, monkeypatch) -> None:
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    sdb = YmsSqliteStore(tmp_path / "tools_boundary.db")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None

    executor = YmsToolExecutor(
        duckdb_store=ddb,
        sqlite_store=sdb,
        current_wafer_id=rec["wafer_id"],
        current_feature_vec=rec["feature_vec"],
    )

    # Happy path across core tools registers expected evidence IDs
    sql_ok = executor.execute("run_readonly_sql", {"sql": "SELECT wafer_id, yield_pct FROM v_wafer_summary LIMIT 3", "purpose": "check"})
    assert sql_ok["ok"] is True and sql_ok["evidence_id"] == "SQL-01"
    hist_ok = executor.execute("inspect_commonality_detail", {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03"})
    assert hist_ok["ok"] is True and hist_ok["evidence_id"] == "HIST-01" and len(hist_ok["recent_records"]) > 0
    sim_ok = executor.execute("find_similar_wafers", {"top_k": "3"})
    assert sim_ok["ok"] is True and sim_ok["evidence_id"] == "SIM-01" and len(sim_ok["matches"]) == 3
    kb_ok = executor.execute("search_yms_knowledge", {"query": "Focus Ring", "defect_type": "Edge-Ring"})
    assert kb_ok["ok"] is True and len(kb_ok["documents"]) > 0

    # Boundary: find_similar_wafers tolerates non-numeric/bool/nan/out-of-range top_k without crashing
    for weird_k in ("abc", True, None, float("nan"), -5, 999):
        res_k = executor.execute("find_similar_wafers", {"top_k": weird_k})
        assert res_k["ok"] is True
        assert 1 <= len(res_k["matches"]) <= 8

    # Negative: non-dict arguments & missing required args must return structured error without bumping counters
    assert executor.execute("find_similar_wafers", None)["error_type"] == "invalid_arguments"  # type: ignore[arg-type]
    assert executor.execute("find_similar_wafers", ["bad"])["error_type"] == "invalid_arguments"  # type: ignore[arg-type]
    assert executor.execute("run_readonly_sql", {"sql": 123})["error_type"] == "invalid_arguments"
    assert executor.execute("run_readonly_sql", {"sql": "SELECT generate_series(1, 100) FROM v_wafer_summary"})["error_type"] == "sql_guard_blocked"
    assert executor.execute("inspect_commonality_detail", {"step_id": "", "tool_id": "ETCH-03"})["error_type"] == "invalid_arguments"
    assert executor.execute("search_yms_knowledge", {"query": "   ", "defect_type": ""})["error_type"] == "invalid_arguments"
    assert executor.execute("query_fdc_equipment_health", {"step_id": "ETCH_MAIN"})["error_type"] == "invalid_arguments"
    assert executor.execute("no_such_tool", {})["error_type"] == "unknown_tool"
    assert executor.sql_counter == 1
    assert executor.hist_counter == 1

    # Negative: empty feature vector + backend exceptions degrade to structured ok=False errors
    empty_vec_exec = YmsToolExecutor(ddb, sdb, rec["wafer_id"], [])
    assert empty_vec_exec.execute("find_similar_wafers", {"top_k": 3})["error_type"] == "missing_feature_vector"

    monkeypatch.setattr(ddb, "get_tool_history", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("ddb down")))
    monkeypatch.setattr(ddb, "find_similar_wafers", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("sim down")))
    monkeypatch.setattr(tools_mod, "search_knowledge_and_cases", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("kb down")))
    monkeypatch.setattr(tools_mod, "query_fdc_equipment_sync", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("fdc down")))

    assert executor.execute("inspect_commonality_detail", {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03"})["error_type"] == "tool_history_error"
    assert executor.execute("find_similar_wafers", {"top_k": 2})["error_type"] == "similarity_search_error"
    assert executor.execute("search_yms_knowledge", {"query": "Edge-Ring"})["error_type"] == "knowledge_search_error"
    assert executor.execute("query_fdc_equipment_health", {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03"})["error_type"] == "fdc_query_error"


def test_stream_yms_recovers_when_llm_calls_blocked_sql_and_weird_tool_args(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "e2e_tool_guard_recovery.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None

    cfg = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=3,
    )

    turn = 0

    class _FakeResp:
        def __init__(self, message: dict) -> None:
            self._msg = message

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": self._msg}], "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90}}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            nonlocal turn
            turn += 1
            if turn == 1:
                return _FakeResp(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc-1",
                                "type": "function",
                                "function": {
                                    "name": "run_readonly_sql",
                                    "arguments": '{"sql": "SELECT generate_series(1, 999999) FROM v_wafer_summary", "purpose": "stress"}',
                                },
                            },
                            {
                                "id": "tc-2",
                                "type": "function",
                                "function": {
                                    "name": "find_similar_wafers",
                                    "arguments": '{"top_k": "bad_int"}',
                                },
                            },
                        ],
                    }
                )
            report = {
                "defect_pattern": "Edge-Ring",
                "is_composite": False,
                "severity": "high",
                "executive_summary": "ETCH-03 CH-B 边缘环异常，SIM-01 与 STAT-01 一致指向该腔室。",
                "root_cause_hypotheses": [
                    {
                        "step_id": "ETCH_MAIN",
                        "tool_id": "ETCH-03",
                        "chamber_id": "CH-B",
                        "confidence": 0.94,
                        "rationale": "STAT-01 & SIM-01 verified",
                        "evidence_ids": ["STAT-01", "SIM-01"],
                    }
                ],
                "cited_evidence_ids": ["ONNX-01", "STAT-01", "SIM-01"],
                "eight_d_draft": {
                    "d2_problem": "Edge-Ring 异常",
                    "d3_containment": ["暂停 CH-B"],
                    "d4_root_cause": "Focus Ring 磨损",
                    "d5_corrective_actions": ["更换聚焦环"],
                    "d6_verification": ["控片验证"],
                },
            }
            return _FakeResp({"role": "assistant", "content": json_dumps(report)})

    def json_dumps(obj: dict) -> str:
        return json.dumps(obj, ensure_ascii=False)

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)

    async def _run() -> list[dict]:
        events: list[dict] = []
        async for evt in graph_mod.stream_yms_analysis(
            wafer_map=np.asarray(rec["wafer_map"], dtype=np.uint8),
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            events.append(evt)
        return events

    events = asyncio.run(_run())
    tool_evts = [e["data"] for e in events if e["event"] == "tool_call"]
    assert len(tool_evts) == 2
    assert tool_evts[0]["result"]["error_type"] == "sql_guard_blocked"
    assert tool_evts[1]["result"]["ok"] is True
    assert tool_evts[1]["result"]["evidence_id"] == "SIM-01"

    done_data = next(e["data"] for e in events if e["event"] == "done")
    aid = done_data["analysis_id"]

    # Write -> Read-back via FastAPI GET endpoint
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)
    read_resp = client.get(f"/api/yms/analyses/{aid}")
    assert read_resp.status_code == 200
    assert read_resp.json()["report"]["cited_evidence_ids"] == ["ONNX-01", "STAT-01", "SIM-01"]


@pytest.mark.parametrize(
    "bad_csv",
    [
        "x,y,status\nabc,1,fail\n",
        "x,y,status\nnan,1,pass\n",
        "x,y,status\n1,inf,fail\n",
        "x,y,status\n1,1,nan\n",
        "x,y,status\n1,1,bad_status\n",
        "1,nan\n0,1\n",
        "1,inf\n0,1\n",
    ],
)
def test_parse_wafer_csv_rejects_non_finite_and_bad_coordinates(bad_csv: str) -> None:
    from app.vision.features import parse_wafer_csv

    with pytest.raises(ValueError, match="CSV"):
        parse_wafer_csv(bad_csv)

    client = TestClient(app)
    resp = client.post("/api/yms/analyses/stream", json={"csv_text": bad_csv, "wafer_id": "   "})
    assert resp.status_code == 422
    assert "CSV" in resp.json()["detail"]


def test_fdc_proxy_sse_propagates_upstream_http_error(monkeypatch) -> None:
    class _FakeErrStreamResp:
        status_code = 422
        headers = {"content-type": "application/json"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def aread(self) -> bytes:
            return b'{"detail":"Invalid CSV waveform header"}'

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def stream(self, method: str, url: str, headers=None, content=None):
            return _FakeErrStreamResp()

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            fdc_base_url="http://fdc.invalid:8001",
            fdc_admin_api_key="",
        ),
    )

    client = TestClient(app)
    resp = client.post(
        "/fdc-proxy/api/uploads/analyze/stream",
        json={"filename": "bad.csv", "content_base64": "e30=", "question": "test"},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert '"stage": "error"' in resp.text
    assert "HTTP 422" in resp.text
    assert "Invalid CSV waveform header" in resp.text


def test_sqlite_corrupted_json_resilience_and_write_readback(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "corrupted_json_resilience.db"
    store = YmsSqliteStore(db_path)

    # 1. Happy path + write -> read-back: valid analysis saved and confirmed
    store.save_analysis(
        analysis_id="YMS-GOOD-01",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.4,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "ETCH-03 CH-B 聚焦环异常",
            "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}],
            "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
            "cited_evidence_ids": ["ONNX-01"],
        },
        trace=[{"node": "ingest_and_classify", "data": {"top1_label": "Edge-Ring"}}],
        usage={"llm_calls": 1, "total_latency_ms": 120},
    )

    # 2. Boundary & negative: insert rows with corrupted JSON, wrong container types, and empty JSON
    with store._connect() as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                analysis_id, wafer_id, lot_id, vision_route, final_pattern,
                yield_pct, status, report_json, trace_json, usage_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "YMS-CORRUPT-01",
                "W-CORRUPT-1",
                "LOT-BAD",
                "onnx_only",
                "Scratch",
                81.0,
                "pending_review",
                "{not-valid-json",
                '{"unexpected":"dict-instead-of-list"}',
                "[1, 2, 3]",
                "2026-12-24T10:00:00+00:00",
                "2026-12-24T10:00:00+00:00",
            ),
        )
        conn.execute(
            """
            INSERT INTO analyses (
                analysis_id, wafer_id, lot_id, vision_route, final_pattern,
                yield_pct, status, report_json, trace_json, usage_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "YMS-WRONGTYPE-02",
                "W-CORRUPT-2",
                "LOT-BAD",
                "vlm_reviewed",
                "Center",
                76.0,
                "pending_review",
                json.dumps(
                    {
                        "executive_summary": "部分嵌套类型异常",
                        "root_cause_hypotheses": ["not-a-dict"],
                        "eight_d_draft": ["not-a-dict"],
                        "cited_evidence_ids": "not-a-list",
                    },
                    ensure_ascii=False,
                ),
                "",
                "null",
                "2026-12-24T10:01:00+00:00",
                "2026-12-24T10:01:00+00:00",
            ),
        )

    corrupt_rec = store.get_analysis("YMS-CORRUPT-01")
    assert corrupt_rec is not None
    assert corrupt_rec["report"] == {}
    assert corrupt_rec["trace"] == []
    assert corrupt_rec["usage"] == {}

    wrong_rec = store.get_analysis("YMS-WRONGTYPE-02")
    assert wrong_rec is not None
    assert wrong_rec["trace"] == []
    assert wrong_rec["usage"] == {}

    recent = store.list_recent_analyses(limit=10)
    by_id = {item["analysis_id"]: item for item in recent}
    assert set(["YMS-GOOD-01", "YMS-CORRUPT-01", "YMS-WRONGTYPE-02"]).issubset(by_id)
    assert by_id["YMS-CORRUPT-01"]["executive_summary"] == ""
    assert by_id["YMS-CORRUPT-01"]["d5_actions"] == []
    assert by_id["YMS-WRONGTYPE-02"]["root_tool"] == ""
    assert by_id["YMS-WRONGTYPE-02"]["cited_evidence_ids"] == []

    # 3. API endpoints & write -> read-back even with corrupted rows present
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)
    client = TestClient(app)

    list_resp = client.get("/api/yms/analyses?limit=10")
    assert list_resp.status_code == 200
    assert len(list_resp.json()["analyses"]) == 3

    detail_resp = client.get("/api/yms/analyses/YMS-CORRUPT-01")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["report"] == {}

    md_resp = client.get("/api/yms/analyses/YMS-CORRUPT-01/report.md")
    assert md_resp.status_code == 200
    assert "W-CORRUPT-1" in md_resp.text

    # Confirm YMS-WRONGTYPE-02 (malformed nested structures) and verify case persistence
    rev_resp = client.post("/api/yms/analyses/YMS-WRONGTYPE-02/review", json={"decision": "confirmed"})
    assert rev_resp.status_code == 200
    cases_resp = client.get("/api/yms/cases?status=active")
    assert cases_resp.status_code == 200
    assert any(c["analysis_id"] == "YMS-WRONGTYPE-02" for c in cases_resp.json()["cases"])


def test_parse_wafer_csv_row_limits_and_early_stop(monkeypatch) -> None:
    from app.vision.features import parse_wafer_csv

    # 1. Happy path at exact boundary: 2x2 coordinate table with max_dim=2, max_coord_rows=4
    ok_coord = "x,y,status\n0,0,1\n1,0,2\n0,1,1\n1,1,1\n"
    arr = parse_wafer_csv(ok_coord, max_dim=2, max_coord_rows=4)
    assert arr.shape == (2, 2)

    # 2. Negative: coordinate row count exceeds max_coord_rows -> fails before parsing bad trailing rows
    too_many_coords = "x,y,status\n0,0,1\n1,0,1\n0,1,1\n1,1,2\n0,0,1\n"
    with pytest.raises(ValueError, match="exceed max allowed"):
        parse_wafer_csv(too_many_coords, max_dim=2, max_coord_rows=4)

    # 3. Negative: early-stop when incremental bounding box exceeds max_dim (does not parse invalid later lines)
    early_bbox_csv = "x,y,status\n0,0,1\n10,0,2\nnot_a_num,bad,bad\n"
    with pytest.raises(ValueError, match="exceed max allowed 4x4"):
        parse_wafer_csv(early_bbox_csv, max_dim=4)

    # 4. Negative: 2D matrix early-stop on row/col count exceeding max_dim
    wide_matrix = "1,1,1,1,1\n1,2,1,1,1\n"
    with pytest.raises(ValueError, match="columns"):
        parse_wafer_csv(wide_matrix, max_dim=4)

    tall_matrix = "1,1\n1,2\n1,1\n1,1\n1,1\n"
    with pytest.raises(ValueError, match="rows"):
        parse_wafer_csv(tall_matrix, max_dim=4)

    # 5. API boundary: > max_dim (129 columns) fails cleanly with 422
    huge_row = ",".join(["1"] * 129)
    client = TestClient(app)
    api_resp = client.post("/api/yms/analyses/stream", json={"csv_text": f"{huge_row}\n{huge_row}\n"})
    assert api_resp.status_code == 422
    assert "128x128" in api_resp.json()["detail"]


def test_vlm_reviewer_all_branches_and_fallbacks(monkeypatch) -> None:
    import httpx

    # 1. _extract_json_object boundaries: dict, non-dict JSON, prose+JSON, malformed braces, plain text
    assert vlm_reviewer._extract_json_object('{"final_label":"Scratch"}') == {"final_label": "Scratch"}
    assert vlm_reviewer._extract_json_object("[1, 2, 3]") is None
    assert vlm_reviewer._extract_json_object('复核结果如下：\n```json\n{"final_label": "Center"}\n```') == {
        "final_label": "Center"
    }
    assert vlm_reviewer._extract_json_object("prefix {not valid json} suffix") is None
    assert vlm_reviewer._extract_json_object("plain text without json") is None

    pred = VisionPrediction(
        top1_label="Edge-Ring",
        top1_prob=0.72,
        top2_label="Scratch",
        top2_prob=0.22,
        margin=0.50,
        probabilities={"Edge-Ring": 0.72, "Scratch": 0.22},
        needs_vlm_review=True,
        vlm_trigger_reasons=["low_confidence", "composite_pattern"],
        inference_ms=1.8,
        feature_summary={
            "radial_ring_fail_rates": [0.05, 0.08, 0.12, 0.22, 0.75],
            "edge_coverage_ratio": 0.80,
            "scratch_line_peak": 0.61,
            "composite_score": 0.65,
        },
        feature_vector=[0.0] * 28,
    )
    wafer = np.ones((24, 24), dtype=np.uint8)

    # 2. Disabled / unconfigured VLM falls back deterministically with composite secondary hint
    disabled_cfg = SimpleNamespace(
        vision_vlm_enabled=False,
        vlm_api_key="key-unused",
        vlm_base_url="https://example.invalid/v1",
        vlm_model="glm-4v-flash",
    )
    res_disabled = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wafer, pred, settings=disabled_cfg))
    assert res_disabled["route"] == "text_fallback"
    assert "vlm_not_configured" in res_disabled["visual_observation"]
    assert res_disabled["is_composite"] is True
    assert res_disabled["secondary_label"] == "Scratch"

    no_key_cfg = SimpleNamespace(
        vision_vlm_enabled=True,
        vlm_api_key="",
        vlm_base_url="https://example.invalid/v1",
        vlm_model="glm-4v-flash",
    )
    res_no_key = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wafer, pred, settings=no_key_cfg))
    assert res_no_key["route"] == "text_fallback"

    # 3. Happy path & field normalization variants via monkeypatched AsyncClient
    mode = "valid_composite"

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            if mode == "valid_composite":
                return _FakeResp(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "final_label": "Edge-Ring",
                                            "is_composite": True,
                                            "secondary_label": "Scratch",
                                            "visual_observation": "边缘环叠加斜向划痕",
                                            "confidence": 0.91,
                                        },
                                        ensure_ascii=False,
                                    )
                                }
                            }
                        ],
                        "usage": {"total_tokens": 88},
                    }
                )
            if mode == "out_of_range_and_unknown_label":
                return _FakeResp(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "final_label": "NotAClass",
                                            "is_composite": 1,
                                            "secondary_label": "Edge-Ring",  # equals fallback final_label -> None
                                            "visual_observation": "",
                                            "confidence": 1.8,
                                        }
                                    )
                                }
                            }
                        ],
                        "usage": {"total_tokens": 12},
                    }
                )
            if mode == "malformed_choices":
                return _FakeResp({"choices": []})
            raise httpx.ReadTimeout("simulated VLM timeout")

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    enabled_cfg = SimpleNamespace(
        vision_vlm_enabled=True,
        vlm_api_key="test-vlm-key",
        vlm_base_url="https://example.invalid/v1",
        vlm_model="glm-4v-flash",
    )

    res_ok = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wafer, pred, settings=enabled_cfg))
    assert res_ok["route"] == "vlm_reviewed"
    assert res_ok["final_label"] == "Edge-Ring"
    assert res_ok["secondary_label"] == "Scratch"
    assert res_ok["is_composite"] is True
    assert abs(res_ok["confidence"] - 0.91) < 1e-6
    assert res_ok["usage"] == {"total_tokens": 88}

    mode = "out_of_range_and_unknown_label"
    res_norm = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wafer, pred, settings=enabled_cfg))
    assert res_norm["route"] == "vlm_reviewed"
    assert res_norm["final_label"] == "Edge-Ring"
    assert res_norm["secondary_label"] is None
    assert res_norm["is_composite"] is True
    assert abs(res_norm["confidence"] - 0.80) < 1e-6
    assert res_norm["visual_observation"].startswith("{")

    mode = "malformed_choices"
    res_malformed = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wafer, pred, settings=enabled_cfg))
    assert res_malformed["route"] == "text_fallback"
    assert "vlm_error:IndexError" in res_malformed["visual_observation"]

    mode = "timeout"
    res_timeout = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wafer, pred, settings=enabled_cfg))
    assert res_timeout["route"] == "text_fallback"
    assert "vlm_error:ReadTimeout" in res_timeout["visual_observation"]


def test_duckdb_corrupt_wafer_json_and_fdc_case_revoke_atomicity(tmp_path, monkeypatch) -> None:
    import duckdb
    from app.analytics.duckdb_store import YmsDuckDBStore

    # 1. DuckDB get_wafer_record handles corrupted/non-list/NULL JSON without 500 crash
    ddb_path = tmp_path / "corrupt_wafer.duckdb"
    conn = duckdb.connect(str(ddb_path))
    conn.execute(
        """
        CREATE TABLE wafers (
            wafer_id VARCHAR PRIMARY KEY, lot_id VARCHAR, slot_no INTEGER,
            product_code VARCHAR, yield_pct DOUBLE, total_dies INTEGER,
            fail_dies INTEGER, is_abnormal BOOLEAN, true_pattern VARCHAR,
            is_composite BOOLEAN, created_date VARCHAR,
            wafer_map_json VARCHAR, feature_vec_json VARCHAR
        );
        CREATE VIEW v_wafer_summary AS
        SELECT wafer_id, lot_id, slot_no, product_code, yield_pct, total_dies, fail_dies,
               is_abnormal, true_pattern, is_composite, created_date FROM wafers;
        """
    )
    conn.execute(
        "INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("W-BAD-JSON", "LOT-X", 1, "PROD", 88.0, 100, 12, True, "Edge-Ring", False, "2026-12-24", "{bad-json", '{"not":"a-list"}'),
    )
    conn.execute(
        "INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("W-GOOD-JSON", "LOT-X", 2, "PROD", 98.0, 100, 2, False, "none", False, "2026-12-24", "[[1,1],[1,2]]", "[0.1, 0.2]"),
    )
    conn.close()

    ddb = YmsDuckDBStore(ddb_path)
    bad_rec = ddb.get_wafer_record("W-BAD-JSON")
    assert bad_rec is not None
    assert bad_rec["wafer_map"] == []
    assert bad_rec["feature_vec"] == []

    good_rec = ddb.get_wafer_record("W-GOOD-JSON")
    assert good_rec is not None
    assert good_rec["wafer_map"] == [[1, 1], [1, 2]]
    assert good_rec["feature_vec"] == [0.1, 0.2]

    # 2. FDC case revoke must NOT write to sqlite archive if upstream DELETE fails (Write -> Read-back atomicity)
    db_path = tmp_path / "fdc_revoke_atomic.db"
    store = YmsSqliteStore(db_path)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            fdc_base_url="http://fdc.invalid:8001",
            fdc_admin_api_key="admin-secret",
            sqlite_path=db_path,
        ),
    )

    upstream_chunks = [{"chunk_id": "case-etch-01", "title": "RF Match Drift", "subsystem": "rf_match", "text": "body"}]
    delete_status = 502

    class _MockResp:
        def __init__(self, status_code: int, payload=None, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text

        def json(self):
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, **kwargs):
            return _MockResp(200, payload=list(upstream_chunks))

        async def delete(self, url: str, **kwargs):
            if delete_status >= 400:
                return _MockResp(delete_status, text="upstream delete failed")
            upstream_chunks.clear()
            return _MockResp(200, payload={"deleted": True})

        async def post(self, url: str, **kwargs):
            body = kwargs.get("json") or {}
            upstream_chunks.append({"chunk_id": body["chunk_id"], "title": body["title"], "subsystem": body["subsystem"], "text": body["body"]})
            return _MockResp(201, payload={"created": True})

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)
    client = TestClient(app)

    # Negative: upstream DELETE fails -> revoke returns 502 and case MUST NOT appear in revoked list
    fail_resp = client.post("/api/hub/fdc/cases/case-etch-01/revoke", json={"reason": "test fail"})
    assert fail_resp.status_code == 502
    assert store.get_archived_fdc_case("case-etch-01") is None
    cases_after_fail = client.get("/api/hub/fdc/cases").json()
    assert cases_after_fail["active_count"] == 1
    assert cases_after_fail["revoked_count"] == 0

    # Happy path + Write -> Read-back: upstream DELETE succeeds -> archived in revoked, then restore returns to active
    delete_status = 200
    ok_resp = client.post("/api/hub/fdc/cases/case-etch-01/revoke", json={"reason": "obsolete"})
    assert ok_resp.status_code == 200
    cases_after_revoke = client.get("/api/hub/fdc/cases").json()
    assert cases_after_revoke["active_count"] == 0
    assert cases_after_revoke["revoked_count"] == 1

    restore_resp = client.post("/api/hub/fdc/cases/case-etch-01/restore")
    assert restore_resp.status_code == 200
    cases_after_restore = client.get("/api/hub/fdc/cases").json()
    assert cases_after_restore["active_count"] == 1
    assert cases_after_restore["revoked_count"] == 0


@pytest.mark.parametrize(
    "bad_sql",
    [
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n < 1000) SELECT v.wafer_id FROM v_wafer_summary v, t",
        "SELECT read_ndjson_auto('/etc/passwd') FROM v_wafer_summary",
        "SELECT duckdb_secrets() FROM v_wafer_summary",
        "SELECT pragma_version() FROM v_wafer_summary",
        "SELECT parquet_metadata('x.parquet') FROM v_wafer_summary",
        "SELECT sniff_csv('x.csv') FROM v_wafer_summary",
        "SELECT version() FROM v_wafer_summary",
        "SELECT current_database() FROM v_wafer_summary",
        "SELECT string_repeat('A', 1000000) FROM v_wafer_summary",
    ],
)
def test_sql_guard_blocks_recursive_cte_and_system_prefix_functions(bad_sql: str) -> None:
    with pytest.raises(SqlGuardError):
        validate_and_rewrite_sql(bad_sql)

    # Non-recursive CTE and string-literal LIMIT rewrite + bad max_limit checks
    ok_cte = validate_and_rewrite_sql(
        "WITH abnormal AS (SELECT wafer_id, yield_pct FROM v_wafer_summary WHERE is_abnormal) SELECT * FROM abnormal LIMIT '5'",
        max_limit=20,
    )
    assert ok_cte.enforced_limit == 20
    assert "LIMIT 20" in ok_cte.sql
    with pytest.raises(SqlGuardError):
        validate_and_rewrite_sql("SELECT wafer_id FROM v_wafer_summary", max_limit=True)  # type: ignore[arg-type]
    with pytest.raises(SqlGuardError):
        validate_and_rewrite_sql("SELECT wafer_id FROM v_wafer_summary", max_limit="bad")  # type: ignore[arg-type]


def test_stream_zero_die_precheck_fdc_proxy_limits_and_registry_resilience(tmp_path, monkeypatch) -> None:
    from app.hub import registry as registry_mod

    client = TestClient(app)

    # 1. All-zero wafer CSV rejected with 422 BEFORE opening SSE stream
    zero_csv_resp = client.post("/api/yms/analyses/stream", json={"csv_text": "0,0\n0,0\n"})
    assert zero_csv_resp.status_code == 422
    assert "有效 Die" in zero_csv_resp.json()["detail"]

    # 2. /fdc-proxy exact query param `q` injection (seq=1 must NOT suppress q=), body size limit 413, & BFF hygiene tolerance
    seen_urls: list[str] = []

    class _FakeResp:
        def __init__(self, payload) -> None:
            self.status_code = 200
            self.headers = {"content-type": "application/json"}
            self.content = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def request(self, method: str, url: str, headers=None, content=None):
            seen_urls.append(url)
            if "api/alarms" in url:
                return _FakeResp(["not-a-dict", {"wafer_id": "w1"}, {"wafer_id": "w1"}, {"wafer_id": "w2"}])
            if "api/wafers/" in url:
                return _FakeResp(
                    {
                        "plot_series": {"P": [{"time": "bad"}, {"time": 2.0}, {"time": 1.0}]},
                        "series": [{"time": 4.0}, {"time": None}, {"time": 1.5}],
                    }
                )
            return _FakeResp([])

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            fdc_base_url="http://fdc.invalid:8001",
            fdc_admin_api_key="",
        ),
    )

    # Query param containing 'q=' as substring (`seq=1`) must still inject `&q=`
    r_seq = client.get("/fdc-proxy/api/knowledge/cases?seq=1")
    assert r_seq.status_code == 200
    assert seen_urls[-1].endswith("/api/knowledge/cases?seq=1&q=")

    # Oversized proxy body rejected with 413 without hitting upstream
    calls_before = len(seen_urls)
    r_big = client.post(
        "/fdc-proxy/api/analyses/stream",
        content=b"x" * (main_mod._MAX_FDC_PROXY_BODY_BYTES + 16),
        headers={"content-type": "application/json"},
    )
    assert r_big.status_code == 413
    assert len(seen_urls) == calls_before

    # Malformed alarm / series points don't break BFF dedup or time sorting
    alarms = client.get("/fdc-proxy/api/alarms").json()
    assert [a["wafer_id"] for a in alarms] == ["w1", "w2"]
    wafer_wf = client.get("/fdc-proxy/api/wafers/l3120").json()
    assert [p["time"] for p in wafer_wf["plot_series"]["P"][:2]] == [1.0, 2.0]
    assert [p["time"] for p in wafer_wf["series"]] == [None, 1.5, 4.0]

    # 3. Registry resilience: corrupt JSON, non-dict agent entry, missing base_url, and broken 200 health JSON
    corrupt_reg = tmp_path / "corrupt_registry.json"
    corrupt_reg.write_text("{broken-json", encoding="utf-8")
    assert registry_mod.load_registry_config(corrupt_reg) == {}

    reg_file = tmp_path / "edge_registry.json"
    reg_file.write_text(
        json.dumps(
            {
                "platform_name": "Edge Hub",
                "agents": [
                    "ignore-non-dict",
                    {"id": "builtin-1", "kind": "builtin"},
                    {"id": "missing-url", "kind": "external_service", "default_base_url": ""},
                    {"id": "fdc-agent", "kind": "external_service", "endpoints": {"health": "health"}},
                ],
            }
        ),
        encoding="utf-8",
    )

    class _BadJsonHealthResp:
        status_code = 200
        headers = {"content-type": "application/json"}

        def json(self):
            raise json.JSONDecodeError("bad", "x", 0)

    class _HealthClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, **kwargs):
            return _BadJsonHealthResp()

    monkeypatch.setattr(httpx, "AsyncClient", _HealthClient)
    hub_cfg = SimpleNamespace(registry_path=reg_file, fdc_base_url="http://fdc.invalid:8001")
    status = asyncio.run(registry_mod.get_hub_agents_status(settings=hub_cfg))
    assert status["total_registered"] == 3
    by_id = {a["id"]: a for a in status["agents"]}
    assert by_id["builtin-1"]["live_status"] == "online"
    assert by_id["missing-url"]["live_status"] == "offline"
    assert by_id["missing-url"]["error"] == "MissingBaseUrl"
    assert by_id["fdc-agent"]["live_status"] == "online"
    assert by_id["fdc-agent"]["health_detail"] == {}


def test_vlm_multimodal_list_llm_malformed_tools_and_review_idempotency(tmp_path, monkeypatch) -> None:
    # 1. VLM multimodal list content + bool confidence + short radial_ring_fail_rates fallback
    pred = VisionPrediction(
        top1_label="Edge-Ring",
        top1_prob=0.74,
        top2_label="Scratch",
        top2_prob=0.20,
        margin=0.54,
        probabilities={"Edge-Ring": 0.74, "Scratch": 0.20},
        needs_vlm_review=True,
        vlm_trigger_reasons=["low_confidence"],
        inference_ms=1.2,
        feature_summary={"radial_ring_fail_rates": [0.1], "composite_score": 0.2},
        feature_vector=[0.0] * 28,
    )
    fallback_short = vlm_reviewer._text_feature_fallback(pred, reason="short_rings")
    assert fallback_short["route"] == "text_fallback"
    assert "边缘环0.0%" in fallback_short["visual_observation"]

    class _ListContentResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": '{"final_label":"Scratch","is_composite":false,"confidence":true,"visual_observation":"斜向划痕"}'}
                            ]
                        }
                    }
                ],
                "usage": "not-a-dict",
            }

    class _VlmClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            return _ListContentResp()

    monkeypatch.setattr(httpx, "AsyncClient", _VlmClient)
    vlm_cfg = SimpleNamespace(
        vision_vlm_enabled=True,
        vlm_api_key="test-key",
        vlm_base_url="https://example.invalid/v1",
        vlm_model="glm-4v-flash",
    )
    res_list = asyncio.run(vlm_reviewer.review_wafer_with_vlm(np.ones((20, 20), dtype=np.uint8), pred, settings=vlm_cfg))
    assert res_list["route"] == "vlm_reviewed"
    assert res_list["final_label"] == "Scratch"
    assert abs(res_list["confidence"] - 0.80) < 1e-6  # bool rejected -> default_conf
    assert res_list["usage"] == {}

    # 2. LLM malformed usage & pre-parsed dict tool arguments + single-step tool cap
    db_path = tmp_path / "llm_malformed_tools.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None

    cfg = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=2,
    )

    step_calls = 0

    class _LlmResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class _LlmClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            nonlocal step_calls
            step_calls += 1
            if step_calls == 1:
                # 7 tool calls (> _MAX_TOOL_CALLS_PER_STEP=6), dict args, malformed entry, bad usage
                tcs = [
                    {"id": "tc-dict", "type": "function", "function": {"name": "find_similar_wafers", "arguments": {"top_k": 2}}},
                    {"id": "tc-missing-fn", "type": "function"},
                ] + [
                    {"id": f"tc-extra-{i}", "type": "function", "function": {"name": "find_similar_wafers", "arguments": '{"top_k": 1}'}}
                    for i in range(5)
                ]
                return _LlmResp(
                    {
                        "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": tcs}}],
                        "usage": {"prompt_tokens": "bad", "completion_tokens": True, "total_tokens": "120"},
                    }
                )
            report = {
                "defect_pattern": "Edge-Ring",
                "is_composite": False,
                "severity": "high",
                "executive_summary": "ETCH-03 CH-B 边缘环异常，SIM-01 交叉验证通过。",
                "root_cause_hypotheses": [
                    {
                        "step_id": "ETCH_MAIN",
                        "tool_id": "ETCH-03",
                        "chamber_id": "CH-B",
                        "confidence": 0.93,
                        "rationale": "STAT-01 + SIM-01",
                        "evidence_ids": ["STAT-01", "SIM-01"],
                    }
                ],
                "cited_evidence_ids": ["ONNX-01", "STAT-01", "SIM-01"],
                "eight_d_draft": {
                    "d2_problem": "Edge-Ring",
                    "d3_containment": ["暂停 CH-B"],
                    "d4_root_cause": "Focus Ring 老化",
                    "d5_corrective_actions": ["更换 CH-B 聚焦环"],
                    "d6_verification": ["控片验证"],
                },
            }
            return _LlmResp({"choices": [{"message": {"role": "assistant", "content": json.dumps(report, ensure_ascii=False)}}], "usage": None})

    monkeypatch.setattr(httpx, "AsyncClient", _LlmClient)

    async def _run_stream() -> list[dict]:
        evts = []
        async for evt in graph_mod.stream_yms_analysis(
            wafer_map=np.asarray(rec["wafer_map"], dtype=np.uint8),
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            evts.append(evt)
        return evts

    evts = asyncio.run(_run_stream())
    tool_evts = [e["data"] for e in evts if e["event"] == "tool_call"]
    assert len(tool_evts) == 7
    assert tool_evts[0]["result"]["ok"] is True
    assert tool_evts[1]["result"]["error_type"] == "invalid_tool_call"
    assert tool_evts[6]["result"]["error_type"] == "tool_call_budget_exceeded"
    done_evt = next(e["data"] for e in evts if e["event"] == "done")
    assert done_evt["usage"]["total_tokens"] == 120
    assert done_evt["report"]["generation_mode"].startswith("deepseek_verified:")

    # 3. Write -> Read-back: submit_review idempotency on duplicate confirm of SAME analysis_id,
    #    while confirming a SECOND distinct analysis_id still increments hit_count, and NaN yield_pct is clamped
    sdb.save_analysis(
        analysis_id="YMS-IDEM-1",
        wafer_id="W-1",
        lot_id="LOT-1",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=float("nan"),
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "summary 1",
            "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}],
            "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
        },
        trace=[],
        usage={},
    )
    saved_1 = sdb.get_analysis("YMS-IDEM-1")
    assert saved_1 is not None and saved_1["yield_pct"] == 0.0

    r1 = sdb.submit_review("YMS-IDEM-1", decision="confirmed", rejection_reason="should_be_cleared")
    assert r1["merged"] is False
    r1_dup = sdb.submit_review("YMS-IDEM-1", decision="confirmed")
    assert r1_dup["case_id"] == r1["case_id"]
    assert r1_dup["merged"] is True
    after_dup = sdb.list_verified_cases(limit=10, status="active")
    case_row = next(c for c in after_dup if c["case_id"] == r1["case_id"])
    assert case_row["hit_count"] == 1
    assert sdb.get_analysis("YMS-IDEM-1")["rejection_reason"] is None

    # Confirming a second distinct analysis with the same signature DOES increment hit_count to 2
    sdb.save_analysis(
        analysis_id="YMS-IDEM-2",
        wafer_id="W-2",
        lot_id="LOT-1",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=80.5,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "summary 2",
            "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}],
            "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
        },
        trace=[],
        usage={},
    )
    r2 = sdb.submit_review("YMS-IDEM-2", decision="confirmed")
    assert r2["case_id"] == r1["case_id"]
    assert r2["merged"] is True
    after_second = sdb.list_verified_cases(limit=10, status="active")
    case_row_2 = next(c for c in after_second if c["case_id"] == r1["case_id"])
    assert case_row_2["hit_count"] == 2


def test_perspective_b_concurrent_review_atomicity_and_negative_token_guards(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "concurrent_review.db"
    store = YmsSqliteStore(db_path)

    # 1. Negative/bool/NaN tokens must never decrement daily_usage.total_tokens
    assert store.check_and_increment_usage("llm", max_limit=True, tokens=10) is False  # type: ignore[arg-type]
    assert store.check_and_increment_usage("llm", max_limit=5, tokens=25) is True
    assert store.check_and_increment_usage("llm", max_limit=5, tokens=-100) is True
    store.add_tokens(-50)
    store.add_tokens(True)  # type: ignore[arg-type]
    obs = store.get_observability_summary()
    assert obs["daily_quota"]["llm_used"] == 2
    assert obs["daily_quota"]["today_tokens"] == 25

    # 2. Concurrent confirmation of the SAME analysis_id -> exactly 1 active CASE-* with hit_count == 1
    store.save_analysis(
        analysis_id="YMS-RACE-SAME",
        wafer_id="W-RACE-0",
        lot_id="LOT-RACE",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=77.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "并发复核测试",
            "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}],
            "eight_d_draft": {"d5_corrective_actions": [None, "更换聚焦环", 123]},
        },
        trace=[],
        usage={},
    )

    def _confirm_same(_idx: int) -> dict:
        return YmsSqliteStore(db_path).submit_review("YMS-RACE-SAME", decision="confirmed")

    with ThreadPoolExecutor(max_workers=8) as pool:
        same_results = list(pool.map(_confirm_same, range(8)))

    same_case_ids = {r["case_id"] for r in same_results}
    assert len(same_case_ids) == 1

    # 3. Concurrent confirmation of 4 DISTINCT analyses with the SAME signature -> single merged CASE-* with hit_count == 5
    distinct_ids = [f"YMS-RACE-D{i}" for i in range(4)]
    for aid in distinct_ids:
        store.save_analysis(
            analysis_id=aid,
            wafer_id=f"W-{aid}",
            lot_id="LOT-RACE",
            vision_route="onnx_only",
            final_pattern="Edge-Ring",
            yield_pct=79.0,
            status="pending_review",
            report={
                "defect_pattern": "Edge-Ring",
                "executive_summary": f"summary {aid}",
                "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}],
                "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
            },
            trace=[],
            usage={},
        )

    def _confirm_distinct(aid: str) -> dict:
        return YmsSqliteStore(db_path).submit_review(aid, decision="confirmed")

    with ThreadPoolExecutor(max_workers=4) as pool:
        distinct_results = list(pool.map(_confirm_distinct, distinct_ids))

    assert {r["case_id"] for r in distinct_results} == same_case_ids

    # Write -> Read-back via FastAPI /api/yms/cases
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)
    client = TestClient(app)
    cases_resp = client.get("/api/yms/cases?status=active")
    assert cases_resp.status_code == 200
    body = cases_resp.json()
    assert body["active_count"] == 1
    assert len(body["cases"]) == 1
    assert body["cases"][0]["hit_count"] == 5
    assert "更换聚焦环" in body["cases"][0]["corrective_action"]


def test_perspective_b_proxy_dot_segment_hop_headers_fdc_client_and_followup_nan(tmp_path, monkeypatch) -> None:
    from app.hub import fdc_client

    # 1. Proxy dot-segment blocking & hop-by-hop header stripping + whitespace wafer_id 400 + payload max_length 422
    forwarded: list[tuple[str, str, dict]] = []

    class _FakeResp:
        def __init__(self, status_code: int = 200, payload=None, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text
            self.headers = {"content-type": "application/json"}
            self.content = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else b""

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return self._payload

    proxy_mode = "ok"

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def request(self, method: str, url: str, headers=None, content=None):
            forwarded.append((method, url, dict(headers or {})))
            return _FakeResp(200, {"ok": True})

        async def get(self, url: str, **kwargs):
            forwarded.append(("GET", url, {}))
            if proxy_mode == "bad_chunks_shape":
                return _FakeResp(200, {"error": "not-a-list"})
            if proxy_mode == "delete_302":
                return _FakeResp(200, [{"chunk_id": "case-redir-1", "title": "T", "text": "B"}])
            if "api/alarms" in url:
                return _FakeResp(200, [{"wafer_id": "../settings?admin=1#frag", "experiment": "l29"}])
            if "api/wafers/" in url:
                # Malformed nested types in FDC wafer detail must not crash _build_fdc_anomaly_result
                return _FakeResp(
                    200,
                    {
                        "top_contributors": ["not-a-dict", {"variable": "Pressure", "subsystem": "vacuum"}],
                        "causal_analysis": {"likely_upstream_roots": [{"unhashable": 1}, "vacuum"]},
                        "multivariate": ["not-a-dict"],
                        "plot_series": "not-a-dict",
                        "detection": "not-a-dict",
                        "top_subsystems": "vacuum_pressure",
                    },
                )
            return _FakeResp(200, [])

        async def delete(self, url: str, **kwargs):
            return _FakeResp(302, text="redirect")

        async def post(self, url: str, **kwargs):
            return _FakeResp(
                200,
                {
                    "choices": [{"message": {"content": "基于 STAT-01 确认聚焦环漂移。"}}],
                    "usage": {"total_tokens": float("nan")},
                },
            )

    db_path = tmp_path / "proxy_fdc_b.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-FU-NAN",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.0,
        status="pending_review",
        report={"defect_pattern": "Edge-Ring", "executive_summary": "summary"},
        trace=[],
        usage={},
    )

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    cfg = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        fdc_base_url="http://fdc.invalid:8001",
        fdc_admin_api_key="secret-key",
        max_daily_llm_calls=50,
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)

    client = TestClient(app)

    # Dot-segment traversal in /fdc-proxy must be blocked with 403 without hitting upstream
    with pytest.raises(main_mod.HTTPException) as exc_dot:
        main_mod._validate_fdc_proxy_target("GET", "api/wafers/.")
    assert exc_dot.value.status_code == 403
    with pytest.raises(main_mod.HTTPException) as exc_dot_ch:
        main_mod._validate_fdc_proxy_target("GET", "api/wafers/./channel")
    assert exc_dot_ch.value.status_code == 403
    assert client.get("/fdc-proxy/api/wafers/.").status_code == 403
    assert client.get("/fdc-proxy/api/wafers/%2e/channel").status_code == 403
    assert forwarded == []

    # Hop-by-hop headers like Transfer-Encoding and Connection must be stripped before forwarding
    ok_proxy = client.get(
        "/fdc-proxy/api/alarms",
        headers={"Transfer-Encoding": "chunked", "Connection": "keep-alive", "X-Custom": "yes"},
    )
    assert ok_proxy.status_code == 200
    fwd_hdrs_lower = {k.lower() for k in forwarded[-1][2]}
    assert "transfer-encoding" not in fwd_hdrs_lower
    assert "connection" not in fwd_hdrs_lower
    assert "x-custom" in fwd_hdrs_lower

    # Whitespace-only wafer_id without csv_text returns 400; oversized fields return 422
    assert client.post("/api/yms/analyses/stream", json={"wafer_id": "   "}).status_code == 400
    assert client.post("/api/yms/analyses/stream", json={"wafer_id": "W" * 130}).status_code == 422
    assert client.post(
        "/api/yms/analyses/YMS-FU-NAN/review",
        json={"decision": "rejected", "rejection_reason": "R" * 205},
    ).status_code == 422

    # hub_fdc_revoke_case handles non-list JSON -> 502 and non-4xx/5xx delete status -> 502
    proxy_mode = "bad_chunks_shape"
    assert client.post("/api/hub/fdc/cases/case-bad-1/revoke", json={"reason": "test"}).status_code == 502
    proxy_mode = "delete_302"
    assert client.post("/api/hub/fdc/cases/case-redir-1/revoke", json={"reason": "test"}).status_code == 502

    # yms_followup tolerates NaN total_tokens without OverflowError/ValueError
    fu_resp = client.post("/api/yms/analyses/YMS-FU-NAN/followup", json={"question": "核心结论？"})
    assert fu_resp.status_code == 200
    assert fu_resp.json()["fallback"] is False
    assert "STAT-01" in fu_resp.json()["answer"]

    # fdc_client URL-encodes dirty wafer_id and survives malformed nested FDC wafer detail
    proxy_mode = "ok"
    forwarded.clear()
    fdc_res = asyncio.run(
        fdc_client.query_fdc_equipment_async("ETCH_MAIN", "ETCH-03", "CH-B", settings=cfg)
    )
    assert fdc_res["connected"] is True
    assert fdc_res["status"] == "anomaly_detected"
    assert fdc_res["primary_subsystem"] == "vacuum_pressure"
    assert fdc_res["causal_summary"]["likely_upstream_roots"] == ["vacuum"]
    assert any("%2Fsettings%3Fadmin%3D1%23frag" in url for _, url, _ in forwarded)


def test_perspective_b_sql_guard_percent_scan_duckdb_null_yield_csv_bom_and_onnx_probs(tmp_path) -> None:
    import duckdb
    from app.vision.features import parse_wafer_csv, render_wafer_png_base64
    from app.vision.onnx_infer import WaferOnnxClassifier

    # 1. SQL guard blocks *_scan/*_attach, literal file replacement scans, and rewrites LIMIT PERCENT
    for bad_sql in (
        "SELECT * FROM json_scan('x.json')",
        "SELECT * FROM v_wafer_summary, excel_scan('x.xlsx')",
        "SELECT * FROM '/etc/passwd'",
        "SELECT * FROM ''",
    ):
        with pytest.raises(SqlGuardError):
            validate_and_rewrite_sql(bad_sql)

    pct_rewritten = validate_and_rewrite_sql(
        "SELECT wafer_id FROM v_wafer_summary LIMIT 50 PERCENT",
        max_limit=15,
    )
    assert pct_rewritten.enforced_limit == 15
    assert "percent" not in pct_rewritten.sql.lower()
    assert "LIMIT 15" in pct_rewritten.sql

    # 2. DuckDB execute_readonly_sql validates bool max_limit via SqlGuardError & tolerates NULL/NaN yield_pct in feature cache
    ddb_path = tmp_path / "null_yield_feature_cache.duckdb"
    conn = duckdb.connect(str(ddb_path))
    conn.execute(
        """
        CREATE TABLE wafers (
            wafer_id VARCHAR PRIMARY KEY, lot_id VARCHAR, slot_no INTEGER,
            product_code VARCHAR, yield_pct DOUBLE, total_dies INTEGER,
            fail_dies INTEGER, is_abnormal BOOLEAN, true_pattern VARCHAR,
            is_composite BOOLEAN, created_date VARCHAR,
            wafer_map_json VARCHAR, feature_vec_json VARCHAR
        );
        CREATE VIEW v_wafer_summary AS
        SELECT wafer_id, lot_id, slot_no, product_code, yield_pct, total_dies, fail_dies,
               is_abnormal, true_pattern, is_composite, created_date FROM wafers;
        """
    )
    conn.execute(
        "INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("W-NULL-Y", "LOT-N", 1, "P1", None, 100, 10, True, "Edge-Ring", False, "2026-12-25", "[[1,2]]", "[1.0, 0.0, 0.0]"),
    )
    conn.execute(
        "INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("W-OK-Y", "LOT-N", 2, "P1", 92.5, 100, 7, False, "none", False, "2026-12-25", "[[1,1]]", "[0.8, 0.6, 0.0]"),
    )
    conn.close()

    ddb = YmsDuckDBStore(ddb_path)
    with pytest.raises(SqlGuardError):
        ddb.execute_readonly_sql("SELECT wafer_id FROM v_wafer_summary", max_limit=True)  # type: ignore[arg-type]
    matches = ddb.find_similar_wafers([1.0, 0.0, 0.0], top_k=2)
    assert len(matches) == 2
    by_wid = {m["wafer_id"]: m for m in matches}
    assert by_wid["W-NULL-Y"]["yield_pct"] == 0.0
    assert by_wid["W-OK-Y"]["yield_pct"] == 92.5

    # 3. Excel UTF-8 BOM + quoted CSV parsing & render_wafer_png_base64 boundary validation
    bom_matrix = parse_wafer_csv('\ufeff"0","1","2"\n"1","2","1"\n')
    assert bom_matrix.tolist() == [[0, 1, 2], [1, 2, 1]]
    bom_coord = parse_wafer_csv('\ufeff"x","y","status"\n"0","0","pass"\n"1","0","fail"\n')
    assert bom_coord.tolist() == [[1, 2]]
    with pytest.raises(ValueError, match="CSV"):
        parse_wafer_csv("\ufeffTime,Pressure,RF Pwr\n1,10,300\n")
    with pytest.raises(ValueError):
        parse_wafer_csv(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        render_wafer_png_base64(np.array([1, 2]), size=64)
    with pytest.raises(ValueError):
        render_wafer_png_base64(np.ones((4, 4), dtype=np.uint8), size=0)

    # 4. ONNX _parse_probabilities sanitizes NaN/Inf/negative values and empty dicts safely
    dummy_clf = object.__new__(WaferOnnxClassifier)
    dummy_clf.classes = ["Center", "Edge-Ring", "none"]
    probs_nan = dummy_clf._parse_probabilities([np.array(["Edge-Ring"]), [{"Center": float("nan"), "Edge-Ring": 1.5, "none": -0.2}]])
    assert probs_nan == {"Center": 0.0, "Edge-Ring": 1.0, "none": 0.0}
    probs_empty = dummy_clf._parse_probabilities([np.array(["Edge-Ring"]), [{}]])
    assert probs_empty == {"Center": 0.0, "Edge-Ring": 1.0, "none": 0.0}


def test_sql_guard_lexical_cte_scoping_blocks_base_table_bypass(tmp_path) -> None:
    import duckdb

    # 1. Adversarial CTE scope-leak / shadowing attacks MUST all be blocked
    bypass_queries = [
        # Sibling UNION branch defining a CTE named after a forbidden base table
        "SELECT wafer_id, wafer_map_json FROM wafers UNION ALL (WITH wafers AS (SELECT wafer_id, '' FROM v_wafer_summary) SELECT * FROM wafers)",
        "(WITH wafers AS (SELECT wafer_id FROM v_wafer_summary) SELECT * FROM wafers) UNION ALL SELECT wafer_id FROM wafers",
        # Forward reference from an earlier sibling CTE to a later sibling CTE named after base table
        "WITH a AS (SELECT wafer_id FROM wafers), wafers AS (SELECT wafer_id FROM v_wafer_summary) SELECT * FROM a",
        # Self-referencing non-recursive CTE attempting to read base table `wafers`
        "WITH wafers AS (SELECT wafer_id FROM wafers) SELECT * FROM wafers",
        # Subquery CTE inside WHERE IN leaking out to outer FROM wafers
        "SELECT wafer_id FROM wafers WHERE wafer_id IN (WITH wafers AS (SELECT wafer_id FROM v_wafer_summary) SELECT wafer_id FROM wafers)",
        # Subquery CTE inside FROM leaking out to outer JOIN wafers
        "SELECT s.wafer_id FROM (WITH wafers AS (SELECT wafer_id FROM v_wafer_summary) SELECT wafer_id FROM wafers) s JOIN wafers w ON s.wafer_id = w.wafer_id",
        # Schema-qualified base table even when CTE shares the unqualified name
        "WITH wafers AS (SELECT wafer_id FROM v_wafer_summary) SELECT wafer_id FROM main.wafers",
        # CTE shadowing an allowed view while never actually querying any allowed view
        "WITH v_wafer_summary AS (SELECT 1 AS x) SELECT * FROM v_wafer_summary",
    ]
    for bad_sql in bypass_queries:
        with pytest.raises(SqlGuardError):
            validate_and_rewrite_sql(bad_sql)

    # 2. Legitimate lexically-scoped CTE queries MUST pass AND execute on real DuckDB
    ddb_path = tmp_path / "cte_scope.duckdb"
    conn = duckdb.connect(str(ddb_path))
    conn.execute(
        """
        CREATE TABLE wafers (
            wafer_id VARCHAR PRIMARY KEY, lot_id VARCHAR, yield_pct DOUBLE,
            secret_col VARCHAR
        );
        CREATE TABLE lot_routing (
            lot_id VARCHAR, step_id VARCHAR, tool_id VARCHAR, chamber_id VARCHAR
        );
        CREATE VIEW v_wafer_summary AS SELECT wafer_id, lot_id, yield_pct FROM wafers;
        CREATE VIEW v_lot_routing AS SELECT lot_id, step_id, tool_id, chamber_id FROM lot_routing;
        INSERT INTO wafers VALUES ('W1', 'L1', 82.0, 'TOP_SECRET'), ('W2', 'L1', 96.5, 'TOP_SECRET');
        INSERT INTO lot_routing VALUES ('L1', 'ETCH_MAIN', 'ETCH-03', 'CH-B');
        """
    )
    conn.close()

    ddb = YmsDuckDBStore(ddb_path)

    # Chained CTEs (b references earlier sibling a + allowed view)
    res_chain = ddb.execute_readonly_sql(
        """
        WITH a AS (SELECT wafer_id, lot_id, yield_pct FROM v_wafer_summary WHERE yield_pct < 90),
             b AS (SELECT a.wafer_id, r.tool_id FROM a JOIN v_lot_routing r ON a.lot_id = r.lot_id)
        SELECT wafer_id, tool_id FROM b LIMIT 10
        """
    )
    assert res_chain["rows"] == [{"wafer_id": "W1", "tool_id": "ETCH-03"}]

    # Top-level WITH shared across UNION ALL branches
    res_union = ddb.execute_readonly_sql(
        """
        WITH base AS (SELECT wafer_id, yield_pct FROM v_wafer_summary)
        SELECT wafer_id FROM base WHERE yield_pct < 90
        UNION ALL
        SELECT wafer_id FROM base WHERE yield_pct >= 90
        """
    )
    assert sorted(r["wafer_id"] for r in res_union["rows"]) == ["W1", "W2"]

    # Nested subquery with its own local CTE
    res_sub = ddb.execute_readonly_sql(
        """
        SELECT sub.wafer_id FROM (
            WITH inner_cte AS (SELECT wafer_id FROM v_wafer_summary WHERE yield_pct > 90)
            SELECT wafer_id FROM inner_cte
        ) sub
        """
    )
    assert res_sub["rows"] == [{"wafer_id": "W2"}]

    # End-to-end guard check: execute_readonly_sql blocks the UNION CTE bypass before touching DuckDB
    with pytest.raises(SqlGuardError):
        ddb.execute_readonly_sql(
            "SELECT wafer_id, secret_col FROM wafers UNION ALL "
            "(WITH wafers AS (SELECT wafer_id, '' FROM v_wafer_summary) SELECT * FROM wafers)"
        )


def test_p1_20_multiturn_llm_quota_cors_hardening_and_fdc_case_resilience(tmp_path, monkeypatch) -> None:
    from dataclasses import replace
    from app.config import get_settings

    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    wafer_map = np.asarray(rec["wafer_map"], dtype=np.uint8)

    valid_report = {
        "defect_pattern": "Edge-Ring",
        "is_composite": False,
        "severity": "high",
        "executive_summary": "ETCH-03 CH-B 边缘环异常，统计与相似晶圆实证一致。",
        "root_cause_hypotheses": [
            {
                "step_id": "ETCH_MAIN",
                "tool_id": "ETCH-03",
                "chamber_id": "CH-B",
                "confidence": 0.94,
                "rationale": "STAT-01 & SIM-01 verified",
                "evidence_ids": ["STAT-01", "SIM-01"],
            }
        ],
        "cited_evidence_ids": ["ONNX-01", "STAT-01", "SIM-01"],
        "eight_d_draft": {
            "d2_problem": "Edge-Ring 异常",
            "d3_containment": ["暂停 CH-B"],
            "d4_root_cause": "聚焦环磨损",
            "d5_corrective_actions": ["更换聚焦环"],
            "d6_verification": ["控片验证"],
        },
    }

    def _make_cfg(db_path, max_llm_calls: int):
        return replace(
            get_settings(),
            deepseek_api_key="test-key",
            deepseek_base_url="https://example.invalid/v1",
            deepseek_model="deepseek-chat",
            vlm_api_key="",
            vision_vlm_enabled=False,
            sqlite_path=db_path,
            max_daily_llm_calls=max_llm_calls,
            max_agent_steps=3,
        )

    # 1. Happy path + Write -> Read-Back: 3-call ReAct + Reflection aligns daily_usage.llm_calls == usage.llm_calls == 3
    db_aligned = tmp_path / "p1_20_aligned.db"
    sdb_aligned = YmsSqliteStore(db_aligned)
    cfg_aligned = _make_cfg(db_aligned, max_llm_calls=5)
    llm_calls_seen: list[int] = []

    async def _fake_chat_3turns(messages, settings, with_tools=True, json_mode=False):
        llm_calls_seen.append(len(llm_calls_seen) + 1)
        idx = len(llm_calls_seen)
        if idx == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc-sim-1",
                                    "type": "function",
                                    "function": {"name": "find_similar_wafers", "arguments": '{"top_k": 2}'},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
            }
        if idx == 2:
            bad_draft = {**valid_report, "cited_evidence_ids": ["ONNX-01", "FAKE-99"]}
            return {
                "choices": [{"message": {"role": "assistant", "content": json.dumps(bad_draft, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
            }
        return {
            "choices": [{"message": {"role": "assistant", "content": json.dumps(valid_report, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
        }

    monkeypatch.setattr(graph_mod, "_call_deepseek_chat", _fake_chat_3turns)

    async def _collect_stream(cfg, sdb):
        evts = []
        async for evt in graph_mod.stream_yms_analysis(
            wafer_map=wafer_map,
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            evts.append(evt)
        return evts

    evts_3 = asyncio.run(_collect_stream(cfg_aligned, sdb_aligned))
    done_3 = next(e["data"] for e in evts_3 if e["event"] == "done")
    assert len(llm_calls_seen) == 3
    assert done_3["usage"]["llm_calls"] == 3
    assert done_3["report"]["generation_mode"] == "deepseek_verified:deepseek-chat"

    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg_aligned)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb_aligned)
    client = TestClient(app)
    obs = client.get("/api/hub/observability").json()
    assert obs["daily_quota"]["llm_used"] == 3
    assert obs["daily_quota"]["llm_remaining"] == 2
    assert obs["recent_trend"][-1]["llm_calls"] == 3

    # 2. Boundary: mid-ReAct circuit breaker halts before 2nd LLM call when max_daily_llm_calls=1
    db_cb_loop = tmp_path / "p1_20_cb_loop.db"
    sdb_cb_loop = YmsSqliteStore(db_cb_loop)
    cfg_cb_loop = _make_cfg(db_cb_loop, max_llm_calls=1)
    llm_calls_seen.clear()
    evts_cb_loop = asyncio.run(_collect_stream(cfg_cb_loop, sdb_cb_loop))
    done_cb_loop = next(e["data"] for e in evts_cb_loop if e["event"] == "done")
    assert len(llm_calls_seen) == 1
    assert done_cb_loop["usage"]["llm_calls"] == 1
    assert done_cb_loop["report"]["generation_mode"] == "deterministic_fallback:daily_llm_circuit_breaker"
    assert sdb_cb_loop.get_observability_summary(max_daily_llm_calls=1)["daily_quota"]["llm_used"] == 1

    # 3. Boundary: circuit breaker before Reflection retry halts before retry LLM call when max_daily_llm_calls=1
    db_cb_retry = tmp_path / "p1_20_cb_retry.db"
    sdb_cb_retry = YmsSqliteStore(db_cb_retry)
    cfg_cb_retry = _make_cfg(db_cb_retry, max_llm_calls=1)
    retry_calls: list[int] = []

    async def _fake_chat_bad_first(messages, settings, with_tools=True, json_mode=False):
        retry_calls.append(len(retry_calls) + 1)
        bad_draft = {**valid_report, "cited_evidence_ids": ["ONNX-01", "FAKE-99"]}
        return {
            "choices": [{"message": {"role": "assistant", "content": json.dumps(bad_draft, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }

    monkeypatch.setattr(graph_mod, "_call_deepseek_chat", _fake_chat_bad_first)
    evts_cb_retry = asyncio.run(_collect_stream(cfg_cb_retry, sdb_cb_retry))
    done_cb_retry = next(e["data"] for e in evts_cb_retry if e["event"] == "done")
    assert len(retry_calls) == 1
    assert done_cb_retry["usage"]["llm_calls"] == 1
    assert done_cb_retry["report"]["generation_mode"] == "deterministic_fallback:daily_llm_circuit_breaker"
    assert sdb_cb_retry.get_observability_summary(max_daily_llm_calls=1)["daily_quota"]["llm_used"] == 1

    # 4. CORS security hardening: default disables credentials with '*', explicit allowlist permits opt-in
    monkeypatch.delenv("CORS_ALLOW_ORIGINS", raising=False)
    monkeypatch.delenv("CORS_ALLOW_CREDENTIALS", raising=False)
    get_settings.cache_clear()
    try:
        default_cors = main_mod.resolve_cors_config(get_settings())
    finally:
        get_settings.cache_clear()
    assert default_cors["allow_origins"] == ["*"]
    assert default_cors["allow_credentials"] is False

    forced_off = main_mod.resolve_cors_config(
        SimpleNamespace(cors_allow_origins=("*",), cors_allow_credentials=True)
    )
    assert forced_off["allow_credentials"] is False

    explicit_on = main_mod.resolve_cors_config(
        SimpleNamespace(cors_allow_origins=("https://fab.example.com",), cors_allow_credentials=True)
    )
    assert explicit_on["allow_origins"] == ["https://fab.example.com"]
    assert explicit_on["allow_credentials"] is True

    cors_resp = client.get("/health", headers={"Origin": "https://evil.example"})
    assert cors_resp.status_code == 200
    assert cors_resp.headers.get("access-control-allow-credentials") != "true"

    # 5. hub_fdc_cases explicit disconnect passthrough & hub_fdc_revoke_case write-ahead archive + rollback
    db_fdc = tmp_path / "p1_20_fdc.db"
    sdb_fdc = YmsSqliteStore(db_fdc)
    sdb_fdc.archive_fdc_case(
        chunk_id="case-old-revoked",
        title="旧作废案例",
        subsystem="vacuum_pressure",
        body="历史正文",
        reason="旧归档",
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb_fdc)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            fdc_base_url="http://fdc.invalid:8001",
            fdc_admin_api_key="adm-key",
            sqlite_path=db_fdc,
        ),
    )

    fdc_mode = "ok"
    delete_calls: list[str] = []

    class _MockResp:
        def __init__(self, status_code: int, payload=None, text: str = "", bad_json: bool = False) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text
            self._bad_json = bad_json

        def json(self):
            if self._bad_json:
                raise ValueError("invalid json")
            return self._payload

    class _FakeFdcClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, **kwargs):
            if fdc_mode == "connect_err":
                raise httpx.ConnectError("refused")
            if fdc_mode == "http_500":
                return _MockResp(500, text="internal err")
            if fdc_mode == "bad_json":
                return _MockResp(200, bad_json=True)
            if fdc_mode == "non_list":
                return _MockResp(200, payload={"unexpected": True})
            return _MockResp(
                200,
                payload=[
                    {
                        "chunk_id": "case-safe-1",
                        "title": "FDC 案例 1",
                        "subsystem": "tcp_rf",
                        "text": "射频匹配异常",
                    }
                ],
            )

        async def delete(self, url: str, **kwargs):
            delete_calls.append(url)
            if fdc_mode == "delete_500":
                return _MockResp(500, text="delete boom")
            if fdc_mode == "delete_timeout":
                raise httpx.ReadTimeout("delete timeout")
            return _MockResp(200, payload={"deleted": True})

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeFdcClient)

    # Connected state
    res_ok = client.get("/api/hub/fdc/cases").json()
    assert res_ok["fdc_connected"] is True
    assert res_ok["fdc_error"] is None
    assert res_ok["active_count"] == 1
    assert res_ok["revoked_count"] == 1

    # Disconnected / malformed states expose fdc_connected=False + fdc_error while keeping local revoked list
    for bad_mode, expected_substr in (
        ("connect_err", "不可达"),
        ("http_500", "HTTP 500"),
        ("bad_json", "JSON"),
        ("non_list", "格式异常"),
    ):
        fdc_mode = bad_mode
        res_bad = client.get("/api/hub/fdc/cases")
        assert res_bad.status_code == 200
        body_bad = res_bad.json()
        assert body_bad["fdc_connected"] is False
        assert expected_substr in (body_bad["fdc_error"] or "")
        assert body_bad["active"] == []
        assert body_bad["revoked_count"] == 1

    # Archive write failure MUST abort BEFORE calling FDC DELETE (zero irreversible case loss)
    fdc_mode = "ok"
    delete_calls.clear()
    orig_archive = sdb_fdc.archive_fdc_case
    monkeypatch.setattr(sdb_fdc, "archive_fdc_case", lambda **_kw: (_ for _ in ()).throw(RuntimeError("sqlite locked")))
    arch_fail = client.post("/api/hub/fdc/cases/case-safe-1/revoke", json={"reason": "test"})
    assert arch_fail.status_code == 500
    assert "中止 FDC 索引摘除" in arch_fail.json()["detail"]
    assert delete_calls == []

    # Upstream DELETE failure rolls back newly written local archive row cleanly
    monkeypatch.setattr(sdb_fdc, "archive_fdc_case", orig_archive)
    for fail_mode, expected_status in (("delete_500", 500), ("delete_timeout", 502)):
        fdc_mode = fail_mode
        r_fail = client.post("/api/hub/fdc/cases/case-safe-1/revoke", json={"reason": "rollback test"})
        assert r_fail.status_code == expected_status
        assert sdb_fdc.get_archived_fdc_case("case-safe-1") is None
        assert len(sdb_fdc.list_revoked_fdc_cases()) == 1

    # Happy write -> read-back: revoke succeeds and persists into revoked archive
    fdc_mode = "ok"
    r_ok = client.post("/api/hub/fdc/cases/case-safe-1/revoke", json={"reason": "确认作废"})
    assert r_ok.status_code == 200
    assert r_ok.json()["case"]["chunk_id"] == "case-safe-1"
    after_revoke = client.get("/api/hub/fdc/cases").json()
    assert after_revoke["revoked_count"] == 2
    assert any(c["chunk_id"] == "case-safe-1" for c in after_revoke["revoked"])


def test_round59_perspective_b_case_restore_guards_strict_json_fdc_proxy_and_duckdb_503(
    tmp_path,
    monkeypatch,
) -> None:
    from dataclasses import replace
    from app.agent.knowledge import search_knowledge_and_cases
    from app.config import get_settings
    from app.db.sqlite_store import ReviewStateError
    from app.hub import fdc_client

    # 1. Case restore state-machine guards (rejected backing analysis & duplicate active signature -> 409)
    db_path = tmp_path / "round59_restore.db"
    sdb = YmsSqliteStore(db_path)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    def _seed(aid: str, summary: str) -> None:
        sdb.save_analysis(
            analysis_id=aid,
            wafer_id="LOT-202612-01-W01",
            lot_id="LOT-202612-01",
            vision_route="onnx_only",
            final_pattern="Edge-Ring",
            yield_pct=79.5,
            status="pending_review",
            report={
                "defect_pattern": "Edge-Ring",
                "executive_summary": summary,
                "root_cause_hypotheses": [
                    {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
                ],
                "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
            },
            trace=[],
            usage={},
        )

    _seed("ANA-R59-1", "ETCH-03/CH-B 边缘环异常")
    cid_1 = sdb.submit_review("ANA-R59-1", decision="confirmed")["case_id"]
    assert cid_1 is not None

    # Happy path: manually revoke confirmed case -> restore succeeds -> repeat restore is idempotent
    assert client.post(f"/api/yms/cases/{cid_1}/revoke", json={"reason": "人工测试撤销"}).status_code == 200
    r_restore_ok = client.post(f"/api/yms/cases/{cid_1}/restore")
    assert r_restore_ok.status_code == 200
    assert r_restore_ok.json()["case"]["status"] == "active"
    r_restore_idem = client.post(f"/api/yms/cases/{cid_1}/restore")
    assert r_restore_idem.status_code == 200
    assert r_restore_idem.json()["case"]["status"] == "active"

    # Negative: rejecting backing analysis auto-revokes CASE-* -> restoring it MUST be blocked with 409 (zero memory poisoning)
    r_rej = client.post(
        "/api/yms/analyses/ANA-R59-1/review",
        json={"decision": "rejected", "rejection_reason": "归因机台错误"},
    )
    assert r_rej.status_code == 200
    assert r_rej.json()["revoked_case_ids"] == [cid_1]

    with pytest.raises(ReviewStateError):
        sdb.restore_verified_case(cid_1)
    r_restore_rej = client.post(f"/api/yms/cases/{cid_1}/restore")
    assert r_restore_rej.status_code == 409
    assert "PITFALL" in r_restore_rej.json()["detail"]

    # Write -> Read-Back: case stays revoked and RAG only yields PITFALL-* without conflicting CASE-*
    cases_after_block = client.get("/api/yms/cases?status=all").json()
    assert cases_after_block["active_count"] == 0
    assert cases_after_block["revoked_count"] == 1
    rag_hits = search_knowledge_and_cases(
        "Edge-Ring ETCH-03 聚焦环",
        defect_type="Edge-Ring",
        sqlite_store=sdb,
        top_k=8,
        include_pitfalls=True,
    )
    assert all(h["evidence_id"] != cid_1 for h in rag_hits)
    assert any(h["evidence_id"] == "PITFALL-ANA-R59-1" for h in rag_hits)

    # Boundary: duplicate active signature conflict -> revoke old confirmed case, confirm new one, restoring old MUST return 409
    _seed("ANA-R59-2", "ETCH-03/CH-B 案例 A")
    cid_a = sdb.submit_review("ANA-R59-2", decision="confirmed")["case_id"]
    assert cid_a is not None
    sdb.revoke_verified_case(cid_a, reason="暂缓")
    _seed("ANA-R59-3", "ETCH-03/CH-B 案例 B")
    cid_b = sdb.submit_review("ANA-R59-3", decision="confirmed")["case_id"]
    assert cid_b is not None and cid_b != cid_a

    r_dup_conflict = client.post(f"/api/yms/cases/{cid_a}/restore")
    assert r_dup_conflict.status_code == 409
    assert cid_b in r_dup_conflict.json()["detail"]
    assert sdb.get_verified_case_counts() == {"active_count": 1, "revoked_count": 2}

    # 2. FDC case restore blocks duplicate restore when archive row is already active (409 without upstream POST)
    sdb.archive_fdc_case(
        chunk_id="case-r59-fdc",
        title="FDC 归档案例",
        subsystem="tcp_rf",
        body="RF 异常",
        reason="误沉淀",
    )
    fdc_post_calls: list[str] = []

    class _FakeFdcRestoreResp:
        status_code = 201
        text = '{"ok": true}'

    class _FakeFdcRestoreClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, **kwargs):
            fdc_post_calls.append(url)
            return _FakeFdcRestoreResp()

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeFdcRestoreClient)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            fdc_base_url="http://fdc.invalid:8001",
            fdc_admin_api_key="adm-key",
            sqlite_path=db_path,
        ),
    )

    first_restore = client.post("/api/hub/fdc/cases/case-r59-fdc/restore")
    assert first_restore.status_code == 200
    assert len(fdc_post_calls) == 1
    assert sdb.list_revoked_fdc_cases() == []

    second_restore = client.post("/api/hub/fdc/cases/case-r59-fdc/restore")
    assert second_restore.status_code == 409
    assert len(fdc_post_calls) == 1

    # 3. Strict RFC 8259 JSON across SQLite persistence, SSE streaming, FDC client 0.0/None/NaN handling & config bounds
    sdb.save_analysis(
        analysis_id="YMS-R59-NAN",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=float("nan"),
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "含非有限数值测试",
            "score": float("inf"),
        },
        trace=[{"node": "tool_call", "data": {"t2": float("nan"), "spe": float("-inf")}}],
        usage={"total_latency_ms": float("nan"), "llm_calls": 1},
    )
    readback_nan = client.get("/api/yms/analyses/YMS-R59-NAN")
    assert readback_nan.status_code == 200
    rb_body = readback_nan.json()
    assert rb_body["yield_pct"] == 0.0
    assert rb_body["report"]["score"] is None
    assert rb_body["trace"][0]["data"]["t2"] is None
    assert rb_body["trace"][0]["data"]["spe"] is None
    assert rb_body["usage"]["total_latency_ms"] is None

    # FDC anomaly builder preserves legitimate 0.0 z_score, falls back on None health_index, and sanitizes NaN/Inf PCA
    fdc_res = fdc_client._build_fdc_anomaly_result(
        step_id="ETCH_MAIN",
        tool_id="ETCH-03",
        chamber_id="CH-B",
        exp_name="l29",
        match_mode="chamber_exact",
        fdc_wid="l2910",
        top_alarm={"experiment": "l29", "health_index": None, "top_variable": "Pressure"},
        detail={
            "detection": {"health_index": 61.5},
            "multivariate": {
                "t2": float("nan"),
                "spe": 0.0,
                "t2_threshold": float("inf"),
                "spe_threshold": 12.4,
                "is_mv_anomaly": True,
            },
            "top_contributors": [
                {"variable": "Pressure", "subsystem": "vacuum_pressure", "z_score": 0.0, "max_abs_z": 9.9},
                {"variable": "RF_Fwd", "subsystem": "bottom_rf", "z_score": float("nan"), "max_abs_z": 4.2},
            ],
        },
        cases=[],
        mapping={"machine_model": "LAM 9600"},
        started_at=0.0,
    )
    assert fdc_res["health_index"] == 61.5
    assert fdc_res["pca"]["t2"] is None
    assert fdc_res["pca"]["spe"] == 0.0
    assert fdc_res["pca"]["t2_threshold"] is None
    assert fdc_res["pca"]["spe_threshold"] == 12.4
    assert fdc_res["root_cause_sensors"][0]["max_z"] == 0.0
    assert fdc_res["root_cause_sensors"][1]["max_z"] == 4.2

    # Config non-finite & out-of-range env vars safely fall back to defaults (never poison /api/yms/settings)
    with monkeypatch.context() as env_mp:
        for key, val in (
            ("VISION_VLM_CONFIDENCE_THRESHOLD", "nan"),
            ("VISION_VLM_MARGIN_THRESHOLD", "1.5"),
            ("APP_PORT", "70000"),
            ("MAX_DAILY_LLM_CALLS", "-10"),
            ("MAX_DAILY_VLM_CALLS", "0"),
        ):
            env_mp.setenv(key, val)
        get_settings.cache_clear()
        sanitized_cfg = get_settings()
        assert sanitized_cfg.vision_vlm_confidence_threshold == 0.78
        assert sanitized_cfg.vision_vlm_margin_threshold == 0.18
        assert sanitized_cfg.app_port == 8002
        assert sanitized_cfg.max_daily_llm_calls == 500
        assert sanitized_cfg.max_daily_vlm_calls == 0
        env_mp.setattr(main_mod, "get_settings", lambda: sanitized_cfg)
        settings_resp = client.get("/api/yms/settings")
        assert settings_resp.status_code == 200
        assert settings_resp.json()["vision_vlm_confidence_threshold"] == 0.78
    get_settings.cache_clear()

    # 4. /fdc-proxy rejects Accept: text/event-stream hijacking on non-stream routes and sanitizes NaN in BFF JSON
    stream_branch_called = False

    class _FakeProxyResp:
        def __init__(self, body: bytes) -> None:
            self.status_code = 200
            self.headers = {"content-type": "application/json"}
            self.content = body

    class _FakeProxyClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def stream(self, *args, **kwargs):
            nonlocal stream_branch_called
            stream_branch_called = True
            raise AssertionError("Non-stream /fdc-proxy route must not enter SSE stream branch")

        async def request(self, method: str, url: str, headers=None, content=None):
            if "api/alarms" in url:
                return _FakeProxyResp(
                    b'[{"wafer_id":"w1","z_score":NaN},{"wafer_id":"w1","z_score":5.0},{"wafer_id":"w2","z_score":Infinity}]'
                )
            return _FakeProxyResp(b'{"ok":true}')

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeProxyClient)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(fdc_base_url="http://fdc.invalid:8001", fdc_admin_api_key=""),
    )
    proxy_alarms = client.get("/fdc-proxy/api/alarms", headers={"Accept": "text/event-stream"})
    assert proxy_alarms.status_code == 200
    assert stream_branch_called is False
    assert "application/json" in proxy_alarms.headers["content-type"]

    def _reject_nan_const(token: str) -> None:
        raise ValueError(f"Non-RFC8259 token: {token}")

    parsed_alarms = json.loads(proxy_alarms.text, parse_constant=_reject_nan_const)
    assert [a["wafer_id"] for a in parsed_alarms] == ["w1", "w2"]
    assert parsed_alarms[0]["z_score"] is None
    assert parsed_alarms[1]["z_score"] is None

    # 5. Missing DuckDB returns structured 503 on catalog/detail/wafer stream, while standalone CSV upload degrades cleanly
    missing_ddb_path = tmp_path / "missing_yms.duckdb"
    missing_cfg = replace(
        get_settings(),
        duckdb_path=missing_ddb_path,
        sqlite_path=db_path,
        deepseek_api_key="",
        vlm_api_key="",
        vision_vlm_enabled=False,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: missing_cfg)
    monkeypatch.setattr(main_mod.YmsDuckDBStore, "from_settings", lambda _cfg=None: YmsDuckDBStore(missing_ddb_path))

    for endpoint in (
        "/api/yms/lots",
        "/api/yms/lots/LOT-202612-01/wafers",
        "/api/yms/wafers/LOT-202612-01-W01",
    ):
        resp_503 = client.get(endpoint)
        assert resp_503.status_code == 503, f"Expected 503 for {endpoint}, got {resp_503.status_code}"
        assert "DuckDB" in resp_503.json()["detail"]

    stream_503 = client.post("/api/yms/analyses/stream", json={"wafer_id": "LOT-202612-01-W01"})
    assert stream_503.status_code == 503
    assert "DuckDB" in stream_503.json()["detail"]

    # Standalone CSV upload with custom lot_id still streams to 'done' cleanly even when DuckDB is missing
    csv_map = "\n".join(
        ",".join("2" if (r in (0, 7) or c in (0, 7)) else "1" for c in range(8))
        for r in range(8)
    )
    with client.stream(
        "POST",
        "/api/yms/analyses/stream",
        json={"csv_text": csv_map, "lot_id": "LOT-OFFLINE-TEST", "wafer_id": "CSV-W1", "force_deep": True},
    ) as csv_resp:
        assert csv_resp.status_code == 200
        sse_text = "".join(csv_resp.iter_text())
    assert "event: done" in sse_text
    assert "event: error" not in sse_text
    for line in sse_text.splitlines():
        if line.startswith("data: "):
            json.loads(line[6:], parse_constant=_reject_nan_const)

    # SSE serializer also strictly rejects/sanitizes NaN emitted by stream generator
    async def _nan_stream(**_kwargs):
        yield {"event": "classify", "data": {"top1_prob": float("nan"), "margin": float("inf")}}
        yield {"event": "done", "data": {"analysis_id": "YMS-NAN-SSE", "status": "fast_pass"}}

    monkeypatch.setattr(main_mod, "stream_yms_analysis", _nan_stream)
    with client.stream("POST", "/api/yms/analyses/stream", json={"csv_text": "1,2\n1,1\n"}) as nan_sse_resp:
        assert nan_sse_resp.status_code == 200
        nan_sse_text = "".join(nan_sse_resp.iter_text())
    data_lines = [ln[6:] for ln in nan_sse_text.splitlines() if ln.startswith("data: ")]
    assert len(data_lines) == 2
    first_evt = json.loads(data_lines[0], parse_constant=_reject_nan_const)
    assert first_evt["top1_prob"] is None
    assert first_evt["margin"] is None


def test_round60_p0_07_stream_body_cap_commonality_nan_guard_and_vlm_composite_override(
    tmp_path,
    monkeypatch,
) -> None:
    """Round 60 (YMS-P0-07): streaming 413 cap on /api/yms/analyses/stream, finite commonality odds_ratio, and VLM is_composite override."""
    from dataclasses import replace
    import math
    from app.analytics.commonality import _compute_lot_commonality
    from app.config import get_settings

    db_path = tmp_path / "r60_p0_07.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(
        get_settings(),
        sqlite_path=db_path,
        deepseek_api_key="test-deepseek-key",
        vlm_api_key="test-vlm-key",
        vision_vlm_enabled=True,
        max_daily_llm_calls=10,
        max_daily_vlm_calls=10,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    # 1. Negative & boundary tests for bounded streaming body on POST /api/yms/analyses/stream
    bad_json = client.post(
        "/api/yms/analyses/stream",
        content=b"{not-valid-json",
        headers={"content-type": "application/json"},
    )
    assert bad_json.status_code == 422

    bad_utf8 = client.post(
        "/api/yms/analyses/stream",
        content=b"\xff\xfe",
        headers={"content-type": "application/json"},
    )
    assert bad_utf8.status_code == 422

    non_obj = client.post(
        "/api/yms/analyses/stream",
        content=b"[1, 2, 3]",
        headers={"content-type": "application/json"},
    )
    assert non_obj.status_code == 422

    too_long_wid = client.post(
        "/api/yms/analyses/stream",
        json={"wafer_id": "W" * 129},
    )
    assert too_long_wid.status_code == 422

    # >2MB csv_text within 3MB JSON cap still returns backward-compatible 400
    oversized_csv = client.post(
        "/api/yms/analyses/stream",
        json={"csv_text": "1" * (2 * 1024 * 1024 + 64)},
    )
    assert oversized_csv.status_code == 400
    assert "2MB" in oversized_csv.json()["detail"]

    # Content-Length exceeding cap returns 413 immediately without buffering body
    monkeypatch.setattr(main_mod, "_MAX_ANALYZE_STREAM_BODY_BYTES", 1024)
    over_cl = client.post(
        "/api/yms/analyses/stream",
        content=b'{"csv_text":"' + (b"1" * 1500) + b'"}',
        headers={"content-type": "application/json"},
    )
    assert over_cl.status_code == 413
    assert "/api/yms/analyses/stream" in over_cl.json()["detail"]

    # Chunked transfer exceeding cap returns 413 via HTTP and aborts incrementally at ASGI stream layer
    over_chunked = client.post(
        "/api/yms/analyses/stream",
        content=(b"a" * 256 for _ in range(10)),
        headers={"content-type": "application/json"},
    )
    assert over_chunked.status_code == 413
    assert "/api/yms/analyses/stream" in over_chunked.json()["detail"]

    chunks_read = 0

    class _FakeStreamingRequest:
        headers: dict[str, str] = {}

        async def stream(self):
            nonlocal chunks_read
            for _ in range(20):
                chunks_read += 1
                yield b"a" * 256

    with pytest.raises(main_mod.HTTPException) as exc_info:
        asyncio.run(main_mod._read_bounded_body(_FakeStreamingRequest(), 1024, label="/api/yms/analyses/stream"))
    assert exc_info.value.status_code == 413
    assert chunks_read == 5
    monkeypatch.setattr(main_mod, "_MAX_ANALYZE_STREAM_BODY_BYTES", 3 * 1024 * 1024)

    # 2. Commonality fisher_exact finite odds_ratio on all-abnormal lot & single-chamber step + happy path
    all_abn_wafers = [(f"W{i}", 60.0 + i, True) for i in range(6)]
    all_abn_routing = [
        (f"W{i}", 10, "ETCH_MAIN", "ETCH-03", "CH-A" if i < 3 else "CH-B")
        for i in range(6)
    ]
    res_all_abn = _compute_lot_commonality("LOT-ALL-ABN", all_abn_wafers, all_abn_routing)
    assert len(res_all_abn["suspects"]) == 2
    for s in res_all_abn["suspects"]:
        assert math.isfinite(s["odds_ratio"]) and s["odds_ratio"] == 1.0
        assert math.isfinite(s["p_value"]) and s["p_value"] == 1.0
    json.dumps(res_all_abn, allow_nan=False)

    single_ch_wafers = [
        ("W1", 65.0, True),
        ("W2", 68.0, True),
        ("W3", 98.0, False),
        ("W4", 99.0, False),
    ]
    single_ch_routing = [(f"W{i}", 10, "LITHO_01", "SCAN-01", "CH-ONLY") for i in range(1, 5)]
    res_single_ch = _compute_lot_commonality("LOT-SINGLE-CH", single_ch_wafers, single_ch_routing)
    assert len(res_single_ch["suspects"]) == 1
    assert res_single_ch["suspects"][0]["odds_ratio"] == 1.0
    assert res_single_ch["suspects"][0]["p_value"] == 1.0
    json.dumps(res_single_ch, allow_nan=False)

    # Positive separation still produces finite 999.0 odds_ratio and detects root chamber
    sep_wafers = [(f"A{i}", 65.0, True) for i in range(5)] + [(f"N{i}", 98.5, False) for i in range(5)]
    sep_routing = (
        [(f"A{i}", 10, "ETCH_MAIN", "ETCH-03", "CH-A") for i in range(5)]
        + [(f"N{i}", 10, "ETCH_MAIN", "ETCH-03", "CH-B") for i in range(5)]
    )
    res_sep = _compute_lot_commonality("LOT-SEP", sep_wafers, sep_routing)
    top_sep = res_sep["suspects"][0]
    assert top_sep["chamber_id"] == "CH-A"
    assert top_sep["odds_ratio"] == 999.0
    assert top_sep["is_significant"] is True
    json.dumps(res_sep, allow_nan=False)

    # 3. VLM real review clears heuristic is_composite=True false positive + strict user_context JSON + Write->Read-Back
    fake_pred = VisionPrediction(
        top1_label="Edge-Ring",
        top1_prob=0.68,
        top2_label="Scratch",
        top2_prob=0.22,
        margin=0.46,
        probabilities={"Edge-Ring": 0.68, "Scratch": 0.22, "none": 0.10},
        needs_vlm_review=True,
        vlm_trigger_reasons=["composite_suspected"],
        inference_ms=1.2,
        feature_summary={
            "yield_pct": 81.2,
            "composite_score": 0.85,
            "radial_ring_fail_rates": [0.02, 0.03, 0.05, 0.10, 0.62],
            "edge_coverage_ratio": 0.78,
            "scratch_line_peak": float("nan"),
        },
        feature_vector=[0.0] * 28,
    )

    class _FakeOnnx:
        def predict(self, _wafer_map, settings=None):
            return fake_pred

    monkeypatch.setattr(
        graph_mod.WaferOnnxClassifier,
        "get_instance",
        classmethod(lambda _cls, _cfg=None: _FakeOnnx()),
    )

    async def _fake_vlm_review(_wafer_map, _pred, settings=None):
        return {
            "evidence_id": "VLM-01",
            "route": "vlm_reviewed",
            "model": "glm-4v-flash",
            "final_label": "Edge-Ring",
            "is_composite": False,
            "secondary_label": None,
            "visual_observation": "纯边缘环缺陷，无叠加划痕。",
            "confidence": 0.93,
            "latency_ms": 120.0,
            "usage": {"total_tokens": 30},
        }

    captured_user_ctx: dict = {}

    async def _fake_deepseek(messages, settings=None, with_tools=True, json_mode=False):
        user_msg = messages[1]["content"]
        ctx_str = user_msg.split("：\n", 1)[1]
        # Must parse under strict RFC 8259 (no NaN/Infinity)
        parsed_ctx = json.loads(
            ctx_str,
            parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 token: {tok}")),
        )
        captured_user_ctx.update(parsed_ctx)
        report = {
            "defect_pattern": "Edge-Ring",
            "is_composite": False,
            "severity": "high",
            "executive_summary": "经 VLM 复核确认为单一 Edge-Ring 缺陷，独立上传无过站上下文。",
            "root_cause_hypotheses": [],
            "eight_d_draft": {
                "d2_problem": "单晶圆边缘环失效，良率 81.2%。",
                "d3_containment": ["补充批次过站与腔室上下文后核查刻蚀机台边缘环状态。"],
                "d4_root_cause": "独立上传缺少 MES 过站数据，暂不做机台归因。",
                "d5_corrective_actions": ["导入完整批次路由与 FDC 数据进一步定位。"],
                "d6_verification": ["建立边缘环定期监控规则并抽检复验。"],
            },
            "cited_evidence_ids": ["ONNX-01", "VLM-01"],
        }
        return {
            "choices": [{"message": {"content": json.dumps(report, ensure_ascii=False), "tool_calls": None}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90},
        }

    monkeypatch.setattr(graph_mod, "review_wafer_with_vlm", _fake_vlm_review)
    monkeypatch.setattr(graph_mod, "_call_deepseek_chat", _fake_deepseek)

    csv_ring = "\n".join(
        ",".join("2" if (r in (0, 7) or c in (0, 7)) else "1" for c in range(8))
        for r in range(8)
    )
    with client.stream(
        "POST",
        "/api/yms/analyses/stream",
        json={"csv_text": csv_ring, "wafer_id": "R60-VLM-CLEAR", "force_deep": True},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        raw_sse = "".join(stream_resp.iter_text())

    assert captured_user_ctx["is_composite"] is False
    assert captured_user_ctx["final_pattern"] == "Edge-Ring"
    assert captured_user_ctx["onnx_evidence"]["summary"]["scratch_line_peak"] is None

    done_payload = None
    for block in raw_sse.split("\n\n"):
        if "event: done" in block:
            for ln in block.splitlines():
                if ln.startswith("data: "):
                    done_payload = json.loads(ln[6:])
    assert done_payload is not None
    assert done_payload["report"]["defect_pattern"] == "Edge-Ring"
    assert done_payload["report"]["is_composite"] is False
    assert done_payload["vision_route"] == "vlm_reviewed"

    # Write -> Read-Back contract check
    readback = client.get(f"/api/yms/analyses/{done_payload['analysis_id']}")
    assert readback.status_code == 200
    rb = readback.json()
    assert rb["final_pattern"] == "Edge-Ring"
    assert rb["vision_route"] == "vlm_reviewed"
    assert rb["report"]["defect_pattern"] == "Edge-Ring"
    assert rb["report"]["severity"] == "high"


def test_round64_p1_21_duckdb_hard_timeout_amplifiers_cartesian_and_keyword_literals(
    tmp_path,
    monkeypatch,
) -> None:
    """Round 64 (YMS-P1-21): DuckDB hard timeout via Timer+interrupt, sql_guard amplifier/Cartesian blocks, and string/comment keyword false-positive fix."""
    from dataclasses import replace
    import threading
    import time
    import duckdb
    from app.config import get_settings

    # 1. Build an isolated DuckDB fixture with realistic rows containing keywords inside data values
    ddb_path = tmp_path / "r64_p1_21.duckdb"
    conn = duckdb.connect(str(ddb_path))
    conn.execute(
        """
        CREATE TABLE wafers (
            wafer_id VARCHAR PRIMARY KEY, lot_id VARCHAR, slot_no INTEGER,
            product_code VARCHAR, yield_pct DOUBLE, total_dies INTEGER,
            fail_dies INTEGER, is_abnormal BOOLEAN, true_pattern VARCHAR,
            is_composite BOOLEAN, created_date VARCHAR,
            wafer_map_json VARCHAR, feature_vec_json VARCHAR
        );
        CREATE TABLE lot_routing (
            lot_id VARCHAR, wafer_id VARCHAR, step_seq INTEGER, step_id VARCHAR,
            tool_id VARCHAR, chamber_id VARCHAR, recipe_id VARCHAR, process_time VARCHAR
        );
        CREATE TABLE tool_history (
            stat_date VARCHAR, step_id VARCHAR, tool_id VARCHAR, chamber_id VARCHAR,
            processed_wafers INTEGER, avg_yield_pct DOUBLE, rf_hours_since_pm DOUBLE,
            pm_event VARCHAR
        );
        CREATE TABLE wat_metrics (
            wafer_id VARCHAR, lot_id VARCHAR, vt_nmos_mv DOUBLE,
            contact_res_ohm DOUBLE, gate_ox_bdv_v DOUBLE, edge_cd_nm DOUBLE
        );
        CREATE VIEW v_wafer_summary AS
            SELECT wafer_id, lot_id, slot_no, product_code, yield_pct, total_dies,
                   fail_dies, is_abnormal, true_pattern, is_composite, created_date
            FROM wafers;
        CREATE VIEW v_lot_routing AS
            SELECT lot_id, wafer_id, step_seq, step_id, tool_id, chamber_id, recipe_id, process_time
            FROM lot_routing;
        CREATE VIEW v_tool_history AS
            SELECT stat_date, step_id, tool_id, chamber_id, processed_wafers,
                   avg_yield_pct, rf_hours_since_pm, pm_event
            FROM tool_history;
        CREATE VIEW v_wat_metrics AS
            SELECT wafer_id, lot_id, vt_nmos_mv, contact_res_ohm, gate_ox_bdv_v, edge_cd_nm
            FROM wat_metrics;
        """
    )
    conn.execute(
        "INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("W1", "LOT-R64", 1, "MERGE-01", 78.5, 100, 21, True, "Edge-Ring", False, "2026-12-26", "[[1,2],[1,1]]", "[1.0, 0.0]"),
    )
    conn.execute(
        "INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("W2", "LOT-R64", 2, "MERGE-01", 98.2, 100, 2, False, "none", False, "2026-12-26", "[[1,1],[1,1]]", "[0.0, 1.0]"),
    )
    conn.execute(
        "INSERT INTO lot_routing VALUES ('LOT-R64', 'W1', 10, 'ETCH_MAIN', 'ETCH-03', 'CH-B', 'RCP-1', '2026-12-26T01:00:00')"
    )
    conn.execute(
        "INSERT INTO lot_routing VALUES ('LOT-R64', 'W2', 10, 'ETCH_MAIN', 'ETCH-03', 'CH-A', 'RCP-1', '2026-12-26T01:10:00')"
    )
    conn.execute(
        "INSERT INTO tool_history VALUES ('2026-12-26', 'ETCH_MAIN', 'ETCH-03', 'CH-B', 42, 79.1, 310.0, 'PM Drop & Chamber Load Update')"
    )
    conn.execute(
        "INSERT INTO wat_metrics VALUES ('W1', 'LOT-R64', 415.0, 18.4, 9.2, 24.5)"
    )
    conn.close()

    ddb = YmsDuckDBStore(ddb_path)

    # 2. Happy path: keywords inside string literals, comments, and quoted aliases MUST pass & run cleanly
    res_literal = ddb.execute_readonly_sql(
        """
        /* analyze yield drop after chamber load & pm update */
        SELECT
            h.tool_id,
            h.pm_event AS "yield drop"
        FROM v_tool_history h
        -- check update / delete / merge strings safely
        WHERE h.pm_event LIKE '%Drop%'
          AND h.pm_event LIKE '%Load%'
          AND h.pm_event LIKE '%Update%'
        """
    )
    assert res_literal["row_count"] == 1
    assert res_literal["rows"][0]["tool_id"] == "ETCH-03"
    assert "Drop" in res_literal["rows"][0]["yield drop"]

    # Dollar-quoted string containing keyword + valid product_code='MERGE-01'
    res_dollar = ddb.execute_readonly_sql(
        "SELECT wafer_id FROM v_wafer_summary WHERE product_code = $$MERGE-01$$ AND true_pattern != 'DELETE'"
    )
    assert res_dollar["row_count"] == 2

    # Valid explicit JOIN ... ON, LEFT JOIN ... ON with AND/OR filter, and JOIN ... USING
    res_join_on = ddb.execute_readonly_sql(
        """
        SELECT w.wafer_id, r.chamber_id, m.contact_res_ohm
        FROM v_wafer_summary w
        JOIN v_lot_routing r ON w.wafer_id = r.wafer_id AND (r.step_id = 'ETCH_MAIN' OR r.step_id = 'CVD_OXIDE')
        LEFT JOIN v_wat_metrics m ON w.wafer_id = m.wafer_id
        ORDER BY w.wafer_id
        """
    )
    assert [r["wafer_id"] for r in res_join_on["rows"]] == ["W1", "W2"]
    assert res_join_on["rows"][0]["contact_res_ohm"] == 18.4

    res_join_using = ddb.execute_readonly_sql(
        "SELECT wafer_id, chamber_id FROM v_wafer_summary JOIN v_lot_routing USING (wafer_id) ORDER BY wafer_id"
    )
    assert [r["chamber_id"] for r in res_join_using["rows"]] == ["CH-B", "CH-A"]

    # 3. Negative / adversarial: amplification functions, Cartesian joins, and keyword smuggling outside literals/comments
    blocked_amplifiers = [
        "SELECT list_resize([1], 10000000) FROM v_wafer_summary",
        "SELECT array_resize([1], 10000000) FROM v_wafer_summary",
        "SELECT lpad('a', 10000000, 'x') FROM v_wafer_summary",
        "SELECT LPAD(wafer_id, 10000000, '0') FROM v_wafer_summary",
        "SELECT rpad('a', 10000000, 'x') FROM v_wafer_summary",
        "SELECT RPAD(wafer_id, 10000000, '0') FROM v_wafer_summary",
        "SELECT bar(100, 0, 100, 10000000) FROM v_wafer_summary",
        "SELECT bitstring('1', 10000000) FROM v_wafer_summary",
        "SELECT main.lpad('a', 1000000, 'x') FROM v_wafer_summary",
        "WITH c AS (SELECT lpad(wafer_id, 999999, 'x') AS s FROM v_wafer_summary) SELECT * FROM c",
    ]
    for sql in blocked_amplifiers:
        with pytest.raises(SqlGuardError, match="Forbidden"):
            validate_and_rewrite_sql(sql)

    blocked_cartesians = [
        "SELECT * FROM v_wafer_summary a, v_lot_routing b",
        "SELECT * FROM v_wafer_summary a, v_wafer_summary b WHERE a.wafer_id = b.wafer_id",
        "SELECT * FROM v_wafer_summary a CROSS JOIN v_lot_routing b",
        "SELECT * FROM v_wafer_summary a NATURAL JOIN v_tool_history b",
        "SELECT * FROM v_wafer_summary a NATURAL LEFT JOIN v_lot_routing b",
        "SELECT * FROM v_wafer_summary a JOIN v_lot_routing b ON 1 = 1",
        "SELECT * FROM v_wafer_summary a JOIN v_lot_routing b ON TRUE",
        "SELECT * FROM v_wafer_summary a JOIN v_lot_routing b ON a.wafer_id = b.wafer_id OR 1 = 1",
        "SELECT * FROM v_wafer_summary a JOIN v_lot_routing b ON a.wafer_id = b.wafer_id OR TRUE",
        "SELECT * FROM v_wafer_summary a JOIN v_lot_routing b ON a.wafer_id = a.wafer_id",
        "SELECT * FROM v_wafer_summary a JOIN v_lot_routing b ON a.yield_pct < 90",
        "SELECT * FROM v_wafer_summary a JOIN v_lot_routing b ON a.wafer_id = b.wafer_id OR a.is_abnormal",
        "WITH x AS (SELECT a.wafer_id FROM v_wafer_summary a CROSS JOIN v_wafer_summary b) SELECT * FROM x",
        "SELECT wafer_id FROM v_wafer_summary WHERE lot_id IN (SELECT a.lot_id FROM v_wafer_summary a, v_lot_routing b)",
    ]
    for sql in blocked_cartesians:
        with pytest.raises(SqlGuardError):
            validate_and_rewrite_sql(sql)

    blocked_smuggling = [
        "SELECT 'safe' FROM v_wafer_summary; DROP TABLE wafers",
        "SELECT 'it''s fine' FROM v_wafer_summary; DELETE FROM v_wafer_summary",
        "SELECT * FROM v_wafer_summary /* drop */ ; PRAGMA database_list",
        "SELECT * FROM v_wafer_summary -- safe comment\n; COPY v_wafer_summary TO 'x.csv'",
        "SELECT 'unterminated string FROM v_wafer_summary",
    ]
    for sql in blocked_smuggling:
        with pytest.raises(SqlGuardError):
            validate_and_rewrite_sql(sql)

    # 4. Boundary & hard-timeout tests on execute_readonly_sql (threading.Timer + conn.interrupt)
    for bad_timeout in (True, False, 0, -0.5, float("nan"), float("inf"), "not-a-number"):
        with pytest.raises(SqlGuardError, match="timeout_sec"):
            ddb.execute_readonly_sql("SELECT wafer_id FROM v_wafer_summary", timeout_sec=bad_timeout)  # type: ignore[arg-type]

    interrupt_events: list[str] = []

    class _SlowInterruptibleConn:
        def __init__(self) -> None:
            self._interrupted = threading.Event()
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.closed = True
            return False

        def interrupt(self) -> None:
            interrupt_events.append("interrupted")
            self._interrupted.set()

        def execute(self, _sql: str):
            # Block until threading.Timer triggers conn.interrupt()
            triggered = self._interrupted.wait(timeout=3.0)
            if triggered:
                raise duckdb.InterruptException("INTERRUPT Error: Interrupted!")
            raise AssertionError("Timer failed to interrupt slow DuckDB execution")

    created_conns: list[_SlowInterruptibleConn] = []

    def _make_slow_conn() -> _SlowInterruptibleConn:
        c = _SlowInterruptibleConn()
        created_conns.append(c)
        return c

    slow_ddb = YmsDuckDBStore(ddb_path)
    monkeypatch.setattr(slow_ddb, "_connect", _make_slow_conn)

    t0 = time.perf_counter()
    with pytest.raises(TimeoutError, match="timed out"):
        slow_ddb.execute_readonly_sql("SELECT wafer_id FROM v_wafer_summary", timeout_sec=0.05)
    elapsed = time.perf_counter() - t0
    assert interrupt_events == ["interrupted"]
    assert created_conns[-1].closed is True
    assert elapsed < 1.5

    # YmsToolExecutor maps TimeoutError to structured error_type='sql_timeout' without crashing ReAct loop
    sdb = YmsSqliteStore(tmp_path / "r64_p1_21_app.db")
    executor_slow = YmsToolExecutor(
        duckdb_store=slow_ddb,
        sqlite_store=sdb,
        current_wafer_id="W1",
        current_feature_vec=[1.0, 0.0],
    )
    orig_exec = slow_ddb.execute_readonly_sql
    monkeypatch.setattr(
        slow_ddb,
        "execute_readonly_sql",
        lambda raw_sql, max_limit=50, **_kw: orig_exec(raw_sql, max_limit=max_limit, timeout_sec=0.05),
    )
    timeout_res = executor_slow.execute(
        "run_readonly_sql",
        {"sql": "SELECT wafer_id FROM v_wafer_summary", "purpose": "验证硬超时兜底"},
    )
    assert timeout_res["ok"] is False
    assert timeout_res["error_type"] == "sql_timeout"
    assert "timed out" in timeout_res["error"]

    # 5. End-to-end ReAct stream + Write -> Read-Back contract:
    #    blocked Cartesian + valid keyword-in-literal SQL -> SQL-01 registered -> persisted & read back via API
    real_ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = real_ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None

    cfg = replace(
        get_settings(),
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vision_vlm_enabled=False,
        sqlite_path=tmp_path / "r64_p1_21_app.db",
        max_daily_llm_calls=10,
        max_agent_steps=3,
    )

    turn = 0

    async def _fake_chat(messages, settings, with_tools=True, json_mode=False):
        nonlocal turn
        turn += 1
        if turn == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc-cartesian",
                                    "type": "function",
                                    "function": {
                                        "name": "run_readonly_sql",
                                        "arguments": json.dumps(
                                            {
                                                "sql": "SELECT * FROM v_wafer_summary a CROSS JOIN v_lot_routing b",
                                                "purpose": "错误笛卡尔积应被拦截",
                                            },
                                            ensure_ascii=False,
                                        ),
                                    },
                                },
                                {
                                    "id": "tc-valid-literal",
                                    "type": "function",
                                    "function": {
                                        "name": "run_readonly_sql",
                                        "arguments": json.dumps(
                                            {
                                                "sql": (
                                                    "/* check yield drop after chamber load */\n"
                                                    "SELECT w.wafer_id, r.chamber_id, w.yield_pct\n"
                                                    "FROM v_wafer_summary w\n"
                                                    "JOIN v_lot_routing r ON w.wafer_id = r.wafer_id\n"
                                                    "WHERE w.lot_id = 'LOT-202612-01' AND r.step_id != 'DROP_STEP'\n"
                                                    "LIMIT 5"
                                                ),
                                                "purpose": "显式 JOIN 与注释/字符串关键词兼容验证",
                                            },
                                            ensure_ascii=False,
                                        ),
                                    },
                                },
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
            }
        report = {
            "defect_pattern": "Edge-Ring",
            "is_composite": False,
            "severity": "high",
            "executive_summary": "ETCH-03 CH-B 边缘环共性异常，显式 JOIN SQL-01 与统计 STAT-01 双重印证。",
            "root_cause_hypotheses": [
                {
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "confidence": 0.94,
                    "rationale": "STAT-01 与 SQL-01 验证 CH-B 良率偏低。",
                    "evidence_ids": ["STAT-01", "SQL-01"],
                }
            ],
            "cited_evidence_ids": ["ONNX-01", "STAT-01", "SQL-01"],
            "eight_d_draft": {
                "d2_problem": "LOT-202612-01 Edge-Ring 异常",
                "d3_containment": ["隔离 ETCH-03 CH-B"],
                "d4_root_cause": "聚焦环磨损引发边缘刻蚀不均",
                "d5_corrective_actions": ["更换 CH-B 聚焦环"],
                "d6_verification": ["控片复测边缘良率"],
            },
        }
        return {
            "choices": [{"message": {"role": "assistant", "content": json.dumps(report, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 30, "total_tokens": 70},
        }

    monkeypatch.setattr(graph_mod, "_call_deepseek_chat", _fake_chat)

    async def _run_r64_stream():
        out = []
        async for evt in graph_mod.stream_yms_analysis(
            wafer_map=np.asarray(rec["wafer_map"], dtype=np.uint8),
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=real_ddb,
            sqlite_store=sdb,
        ):
            out.append(evt)
        return out

    evts = asyncio.run(_run_r64_stream())
    tool_evts = [e["data"] for e in evts if e["event"] == "tool_call"]
    assert len(tool_evts) == 2
    assert tool_evts[0]["result"]["ok"] is False
    assert tool_evts[0]["result"]["error_type"] == "sql_guard_blocked"
    assert tool_evts[1]["result"]["ok"] is True
    assert tool_evts[1]["result"]["evidence_id"] == "SQL-01"
    assert tool_evts[1]["result"]["row_count"] >= 1

    done_evt = next(e["data"] for e in evts if e["event"] == "done")
    aid = done_evt["analysis_id"]

    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)
    rb_resp = client.get(f"/api/yms/analyses/{aid}")
    assert rb_resp.status_code == 200
    rb_body = rb_resp.json()
    assert rb_body["report"]["defect_pattern"] == "Edge-Ring"
    assert rb_body["report"]["executive_summary"]
    assert "SQL-01" in rb_body["report"]["cited_evidence_ids"]
    assert rb_body["report"]["eight_d_draft"]["d5_corrective_actions"] == ["更换 CH-B 聚焦环"]


def test_round70_p0_08_admin_origin_guard_and_sql_cartesian_bypass_closure(tmp_path, monkeypatch) -> None:
    """Round 70 P0-08: block cross-origin FDC admin-key elevation under wildcard CORS & close SQL Cartesian bypasses."""
    import duckdb

    upstream_calls: list[tuple[str, str, dict]] = []
    fdc_chunks: list[dict] = [
        {
            "chunk_id": "case-r70-sec-01",
            "title": "RF Reflected Power Drift",
            "subsystem": "rf_power",
            "text": "更换匹配网络电容后反射功率恢复正常。",
        }
    ]

    class _FakeResp:
        def __init__(self, status_code: int = 200, payload=None, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text
            self.headers = {"content-type": "application/json"}
            self.content = (
                json.dumps(payload, ensure_ascii=False).encode("utf-8")
                if payload is not None
                else text.encode("utf-8")
            )

        def json(self):
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def request(self, method: str, url: str, headers=None, content=None):
            upstream_calls.append((method, url, dict(headers or {})))
            return _FakeResp(200, {"ok": True, "updated": True})

        async def get(self, url: str, headers=None, **kwargs):
            upstream_calls.append(("GET", url, dict(headers or {})))
            if url.endswith("/api/knowledge/chunks"):
                return _FakeResp(200, list(fdc_chunks))
            return _FakeResp(200, [])

        async def delete(self, url: str, headers=None, **kwargs):
            upstream_calls.append(("DELETE", url, dict(headers or {})))
            cid = url.rsplit("/", 1)[-1]
            fdc_chunks[:] = [c for c in fdc_chunks if c["chunk_id"] != cid]
            return _FakeResp(200, {"deleted": cid})

        async def post(self, url: str, headers=None, json=None, **kwargs):
            upstream_calls.append(("POST", url, dict(headers or {})))
            if isinstance(json, dict) and json.get("chunk_id"):
                fdc_chunks.append(
                    {
                        "chunk_id": json["chunk_id"],
                        "title": json.get("title", ""),
                        "subsystem": json.get("subsystem", "vacuum_pressure"),
                        "text": json.get("body", ""),
                    }
                )
            return _FakeResp(201, {"created": True})

    db_path = tmp_path / "r70_p0_08.db"
    sdb = YmsSqliteStore(db_path)
    cfg_wildcard = SimpleNamespace(
        fdc_base_url="http://fdc.invalid:8001",
        fdc_admin_api_key="prod-fdc-secret-key",
        cors_allow_origins=("*",),
        cors_allow_credentials=False,
        sqlite_path=db_path,
    )
    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg_wildcard)

    client = TestClient(app, base_url="http://47.117.110.79:8002")

    # 1. Negative / adversarial: cross-origin, different-port, null, malformed Origin, and Sec-Fetch-Site: cross-site
    #    MUST be blocked with 403 across all 3 admin-key-elevated routes with ZERO upstream calls or SQLite writes.
    adversarial_headers = [
        {"Origin": "https://evil.example"},
        {"Origin": "http://47.117.110.79:9999"},
        {"Origin": "https://47.117.110.79:8002"},
        {"Origin": "null"},
        {"Origin": "javascript:alert(1)"},
        {"Origin": "http://47.117.110.79:8002/evil-path"},
        {"Origin": "http://user:pass@47.117.110.79:8002"},
        {"Sec-Fetch-Site": "cross-site"},
    ]
    for hdrs in adversarial_headers:
        r_put = client.put("/fdc-proxy/api/settings", json={"z_threshold": 6.0}, headers=hdrs)
        assert r_put.status_code == 403, f"PUT settings not blocked for {hdrs}: {r_put.status_code}"
        assert isinstance(r_put.json().get("detail"), str) and r_put.json()["detail"]

        r_rev = client.post(
            "/api/hub/fdc/cases/case-r70-sec-01/revoke",
            json={"reason": "cross-origin attack"},
            headers=hdrs,
        )
        assert r_rev.status_code == 403, f"revoke not blocked for {hdrs}: {r_rev.status_code}"

        r_res = client.post("/api/hub/fdc/cases/case-r70-sec-01/restore", headers=hdrs)
        assert r_res.status_code == 403, f"restore not blocked for {hdrs}: {r_res.status_code}"

    assert upstream_calls == []
    assert sdb.list_revoked_fdc_cases() == []

    # Non-admin read proxy remains accessible with Origin header (no admin key injected)
    r_read = client.get("/fdc-proxy/api/alarms", headers={"Origin": "https://dashboard.example"})
    assert r_read.status_code == 200
    assert upstream_calls[-1][0] == "GET"
    assert not any(k.lower() == "x-api-key" for k in upstream_calls[-1][2])

    # 2. Happy path + Write -> Read-Back closed loop:
    #    same-origin PUT settings, same-origin revoke -> SQLite archived -> cross-origin restore blocked ->
    #    same-origin restore -> active again; plus explicit CORS_ALLOW_ORIGINS & TLS-proxy same-host.
    same_origin_hdrs = {"Origin": "http://47.117.110.79:8002"}
    ok_put = client.put("/fdc-proxy/api/settings", json={"z_threshold": 5.2}, headers=same_origin_hdrs)
    assert ok_put.status_code == 200
    assert upstream_calls[-1][2].get("X-API-Key") == "prod-fdc-secret-key"

    ok_rev = client.post(
        "/api/hub/fdc/cases/case-r70-sec-01/revoke",
        json={"reason": "同源人工核销"},
        headers=same_origin_hdrs,
    )
    assert ok_rev.status_code == 200
    assert ok_rev.json()["case"]["chunk_id"] == "case-r70-sec-01"
    assert any(m == "DELETE" and h.get("X-API-Key") == "prod-fdc-secret-key" for m, _, h in upstream_calls)

    # Read-back via GET /api/hub/fdc/cases confirms revoked state persisted
    cases_after_rev = client.get("/api/hub/fdc/cases").json()
    assert cases_after_rev["revoked_count"] == 1
    assert cases_after_rev["active_count"] == 0
    assert cases_after_rev["revoked"][0]["chunk_id"] == "case-r70-sec-01"

    # Cross-origin restore attempt is blocked and leaves case revoked
    calls_before = len(upstream_calls)
    blk_res = client.post(
        "/api/hub/fdc/cases/case-r70-sec-01/restore",
        headers={"Origin": "https://evil.example"},
    )
    assert blk_res.status_code == 403
    assert len(upstream_calls) == calls_before

    # Same-origin restore succeeds and read-back shows restored active case
    ok_res = client.post(
        "/api/hub/fdc/cases/case-r70-sec-01/restore",
        headers=same_origin_hdrs,
    )
    assert ok_res.status_code == 200
    assert ok_res.json() == {"restored": "case-r70-sec-01", "status": "active"}
    cases_after_res = client.get("/api/hub/fdc/cases").json()
    assert cases_after_res["revoked_count"] == 0
    assert cases_after_res["active_count"] == 1
    assert cases_after_res["active"][0]["chunk_id"] == "case-r70-sec-01"

    # Boundary: explicit CORS_ALLOW_ORIGINS (with trailing slash & uppercase) and HTTPS proxy Host match succeed
    cfg_explicit = SimpleNamespace(
        fdc_base_url="http://fdc.invalid:8001",
        fdc_admin_api_key="prod-fdc-secret-key",
        cors_allow_origins=("HTTPS://Fab-UI.Example:443/",),
        cors_allow_credentials=True,
        sqlite_path=db_path,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg_explicit)
    ok_explicit = client.put(
        "/fdc-proxy/api/settings",
        json={"z_threshold": 5.0},
        headers={"Origin": "https://fab-ui.example"},
    )
    assert ok_explicit.status_code == 200
    proxy_client = TestClient(app, base_url="http://fab.internal")
    ok_tls_proxy = proxy_client.put(
        "/fdc-proxy/api/settings",
        json={"z_threshold": 4.8},
        headers={"Origin": "https://fab.internal"},
    )
    assert ok_tls_proxy.status_code == 200

    # 3. SQL Guard Cartesian product bypass closure (negative + positive DuckDB execution)
    blocked_bypasses = [
        "SELECT a.wafer_id FROM v_lot_routing a JOIN v_lot_routing b ON a.wafer_id IS NOT NULL AND b.wafer_id IS NOT NULL",
        "SELECT a.wafer_id FROM v_lot_routing a JOIN v_lot_routing b ON a.wafer_id = a.wafer_id AND b.wafer_id = b.wafer_id",
        "SELECT w.wafer_id FROM v_wafer_summary w JOIN v_wat_metrics m ON slot_no IS NOT NULL",
        "SELECT w.wafer_id FROM v_wafer_summary w JOIN v_lot_routing r ON w.wafer_id != r.wafer_id",
        "SELECT w.wafer_id FROM v_wafer_summary w JOIN v_lot_routing r ON w.wafer_id > r.wafer_id",
        "SELECT a.wafer_id FROM v_lot_routing a JOIN v_lot_routing b ON a.wafer_id = a.lot_id AND b.wafer_id = b.lot_id",
        "SELECT w.wafer_id FROM v_wafer_summary w JOIN v_wat_metrics m ON w.slot_no = slot_no",
        "SELECT w.wafer_id FROM v_wafer_summary w JOIN v_lot_routing r ON (w.wafer_id = r.wafer_id OR 1 = 1) AND w.lot_id = 'LOT-1'",
        "SELECT w.wafer_id FROM v_wafer_summary w JOIN v_lot_routing r ON w.wafer_id = r.wafer_id OR r.chamber_id IS NOT NULL",
        "SELECT w.wafer_id FROM v_wafer_summary w JOIN v_lot_routing r ON (w.wafer_id = w.wafer_id) AND r.step_id = 'ETCH_MAIN'",
        "WITH c AS (SELECT a.wafer_id FROM v_lot_routing a JOIN v_lot_routing b ON a.wafer_id IS NOT NULL AND b.wafer_id IS NOT NULL) SELECT * FROM c",
    ]
    for bad_sql in blocked_bypasses:
        with pytest.raises(SqlGuardError, match="Cartesian product guard"):
            validate_and_rewrite_sql(bad_sql)

    # Positive real DuckDB queries with legitimate joins (equi, function-wrapped, AND filters, nested OR)
    ddb_path = tmp_path / "r70_sql_guard.duckdb"
    conn = duckdb.connect(str(ddb_path))
    conn.execute(
        """
        CREATE TABLE wafers (wafer_id VARCHAR, lot_id VARCHAR, slot_no INTEGER, yield_pct DOUBLE, created_date VARCHAR);
        CREATE TABLE lot_routing (lot_id VARCHAR, wafer_id VARCHAR, step_seq INTEGER, step_id VARCHAR, tool_id VARCHAR, chamber_id VARCHAR);
        CREATE TABLE tool_history (stat_date VARCHAR, step_id VARCHAR, tool_id VARCHAR, chamber_id VARCHAR, avg_yield_pct DOUBLE);
        CREATE TABLE wat_metrics (wafer_id VARCHAR, lot_id VARCHAR, contact_res_ohm DOUBLE);
        CREATE VIEW v_wafer_summary AS SELECT * FROM wafers;
        CREATE VIEW v_lot_routing AS SELECT * FROM lot_routing;
        CREATE VIEW v_tool_history AS SELECT * FROM tool_history;
        CREATE VIEW v_wat_metrics AS SELECT * FROM wat_metrics;
        INSERT INTO wafers VALUES ('W1', 'L1', 1, 80.5, '2026-12-26');
        INSERT INTO lot_routing VALUES ('L1', 'W1', 10, 'ETCH_MAIN', 'ETCH-03', 'CH-B');
        INSERT INTO tool_history VALUES ('2026-12-26', 'ETCH_MAIN', 'ETCH-03', 'CH-B', 81.0);
        INSERT INTO wat_metrics VALUES ('W1', 'L1', 19.2);
        """
    )
    conn.close()
    ddb = YmsDuckDBStore(ddb_path)

    valid_queries = [
        "SELECT w.wafer_id, r.chamber_id FROM v_wafer_summary w JOIN v_lot_routing r ON w.wafer_id = r.wafer_id AND r.chamber_id IS NOT NULL",
        "SELECT w.wafer_id, r.chamber_id FROM v_wafer_summary w JOIN v_lot_routing r ON LOWER(w.wafer_id) = LOWER(r.wafer_id)",
        "SELECT w.wafer_id, m.contact_res_ohm FROM v_wafer_summary w LEFT JOIN v_wat_metrics m ON w.wafer_id = m.wafer_id",
        "SELECT w.wafer_id, r.chamber_id FROM v_wafer_summary w JOIN v_lot_routing r ON (w.wafer_id = r.wafer_id OR w.lot_id = r.lot_id) AND r.step_id = 'ETCH_MAIN'",
        "SELECT w.wafer_id, h.avg_yield_pct FROM v_wafer_summary w JOIN v_tool_history h ON created_date = stat_date",
    ]
    for q in valid_queries:
        res = ddb.execute_readonly_sql(q)
        assert res["row_count"] == 1, f"Valid join query returned unexpected rows for: {q}"


def test_round80_p0_09_all_mutation_origin_guard_and_chained_join_sql_hardening(tmp_path, monkeypatch) -> None:
    """Round 80 P0-09: enforce same-origin guard on all state-mutating/quota routes & close chained-JOIN / DoS SQL bypasses."""
    import duckdb

    upstream_calls: list[tuple[str, str]] = []

    class _FakeResp:
        def __init__(self, status_code: int = 200, payload=None) -> None:
            self.status_code = status_code
            self._payload = payload if payload is not None else {"ok": True}
            self.headers = {"content-type": "application/json"}
            self.content = json.dumps(self._payload, ensure_ascii=False).encode("utf-8")

        def json(self):
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def request(self, method: str, url: str, headers=None, content=None):
            upstream_calls.append((method, url))
            return _FakeResp(200, {"ok": True})

    db_path = tmp_path / "r80_p0_09.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-R80-01",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.5,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "ETCH-03 CH-B 聚焦环磨损导致边缘环异常。",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["停机更换 CH-B 聚焦环"]},
        },
        trace=[],
        usage={},
    )

    cfg_wildcard = SimpleNamespace(
        deepseek_api_key="",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        fdc_base_url="http://fdc.invalid:8001",
        fdc_admin_api_key="secret",
        cors_allow_origins=("*",),
        cors_allow_credentials=False,
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        sqlite_path=db_path,
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
    )
    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg_wildcard)

    # Backward-compatible alias preserved
    assert main_mod._assert_same_origin_for_admin_mutation is main_mod._assert_same_origin_for_mutation

    client = TestClient(app, base_url="http://47.117.110.79:8002")

    # 1. Negative / adversarial: untrusted cross-origin headers MUST be blocked (403) on ALL mutation & quota routes
    bad_headers_list = [
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Origin": "http://47.117.110.79:9999"},
        {"Sec-Fetch-Site": "cross-site"},
    ]
    mutation_requests = [
        ("POST", "/api/yms/analyses/stream", {"wafer_id": "LOT-202612-01-W01"}),
        ("POST", "/api/yms/analyses/YMS-R80-01/review", {"decision": "confirmed"}),
        ("POST", "/api/yms/analyses/YMS-R80-01/followup", {"question": "聚焦环磨损多少小时？"}),
        ("POST", "/api/yms/cases/CASE-FAKE01/revoke", {"reason": "csrf"}),
        ("POST", "/api/yms/cases/CASE-FAKE01/restore", None),
        ("POST", "/fdc-proxy/api/analyses/stream", {"wafer_id": "l2918", "question": "test"}),
        ("POST", "/fdc-proxy/api/uploads/analyze/stream", {"filename": "a.csv", "content_b64": "YQ=="}),
        ("POST", "/fdc-proxy/api/analyses/A1/followup", {"question": "test"}),
        ("POST", "/fdc-proxy/api/analyses/A1/review", {"decision": "confirmed"}),
        ("POST", "/fdc-proxy/api/analyses/A1/promote-case", {"note": "evil"}),
    ]
    for hdrs in bad_headers_list:
        for method, path, body in mutation_requests:
            resp = client.request(method, path, json=body, headers=hdrs) if body is not None else client.request(method, path, headers=hdrs)
            assert resp.status_code == 403, f"{method} {path} not blocked for {hdrs}: {resp.status_code}"
            detail = resp.json().get("detail")
            assert isinstance(detail, str) and detail.strip()

    assert upstream_calls == []
    assert sdb.get_analysis("YMS-R80-01")["status"] == "pending_review"
    assert sdb.list_verified_cases(status="active") == []

    # Read endpoints remain accessible cross-origin
    assert client.get("/api/yms/cases", headers={"Origin": "https://dashboard.example"}).status_code == 200
    assert client.get("/fdc-proxy/api/alarms", headers={"Origin": "https://dashboard.example"}).status_code == 200

    # 2. Happy path + Write -> Read-Back closed loop with same-origin & explicit CORS_ALLOW_ORIGINS & CLI
    same_origin = {"Origin": "http://47.117.110.79:8002"}
    r_confirm = client.post(
        "/api/yms/analyses/YMS-R80-01/review",
        json={"decision": "confirmed"},
        headers=same_origin,
    )
    assert r_confirm.status_code == 200
    cid = r_confirm.json()["case_id"]
    assert cid and cid.startswith("CASE-")

    cases_active = client.get("/api/yms/cases?status=all").json()
    assert cases_active["active_count"] == 1
    assert cases_active["cases"][0]["case_id"] == cid

    # Cross-origin revoke on real case is blocked and leaves it active
    assert client.post(
        f"/api/yms/cases/{cid}/revoke",
        json={"reason": "evil"},
        headers={"Origin": "https://evil.example"},
    ).status_code == 403
    assert client.get("/api/yms/cases?status=all").json()["active_count"] == 1

    # Same-origin revoke -> read-back revoked -> cross-origin restore blocked -> same-origin restore -> active
    assert client.post(
        f"/api/yms/cases/{cid}/revoke",
        json={"reason": "同源核销"},
        headers=same_origin,
    ).status_code == 200
    assert client.get("/api/yms/cases?status=all").json()["revoked_count"] == 1

    assert client.post(
        f"/api/yms/cases/{cid}/restore",
        headers={"Sec-Fetch-Site": "cross-site"},
    ).status_code == 403
    assert client.get("/api/yms/cases?status=all").json()["revoked_count"] == 1

    assert client.post(f"/api/yms/cases/{cid}/restore", headers=same_origin).status_code == 200
    restored_list = client.get("/api/yms/cases?status=all").json()
    assert restored_list["active_count"] == 1
    assert restored_list["revoked_count"] == 0

    # Same-origin followup & FDC proxy mutation succeed; non-browser CLI (no Origin) also succeeds
    fu_ok = client.post(
        "/api/yms/analyses/YMS-R80-01/followup",
        json={"question": "请总结根因"},
        headers=same_origin,
    )
    assert fu_ok.status_code == 200 and fu_ok.json()["answer"]
    assert client.post(
        "/fdc-proxy/api/analyses/A1/promote-case",
        json={"note": "同源沉淀"},
        headers=same_origin,
    ).status_code == 200
    assert client.post("/fdc-proxy/api/analyses/A1/review", json={"decision": "confirmed"}).status_code == 200

    # Explicit non-wildcard CORS_ALLOW_ORIGINS allows trusted frontend origin
    cfg_trusted = SimpleNamespace(**{**cfg_wildcard.__dict__, "cors_allow_origins": ("https://fab-ui.example",)})
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg_trusted)
    assert client.post(
        "/api/yms/analyses/YMS-R80-01/followup",
        json={"question": "可信源追问"},
        headers={"Origin": "https://fab-ui.example"},
    ).status_code == 200

    # 3. SQL Guard: block chained-JOIN unlinked RHS, unqualified same-table columns, COALESCE tautology & DoS/secret funcs
    chained_and_unq_bypasses = [
        "SELECT a.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON a.wafer_id = b.wafer_id JOIN v_wat_metrics c ON a.wafer_id = b.wafer_id",
        "SELECT a.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON a.wafer_id = b.wafer_id JOIN v_wat_metrics c ON a.lot_id = b.lot_id AND c.contact_res_ohm > 0",
        "SELECT w.wafer_id FROM v_wafer_summary w JOIN v_lot_routing r ON w.slot_no = total_dies",
        "SELECT w.wafer_id FROM v_wafer_summary w JOIN v_lot_routing r ON slot_no = total_dies",
        "SELECT w.wafer_id FROM v_wafer_summary w JOIN v_lot_routing r ON COALESCE(r.wafer_id, w.wafer_id) = r.wafer_id",
        "WITH c AS (SELECT wafer_id, lot_id FROM v_wafer_summary) SELECT c.wafer_id FROM c JOIN v_lot_routing r ON c.wafer_id = r.wafer_id JOIN v_wat_metrics m ON c.wafer_id = r.wafer_id",
    ]
    for bad_sql in chained_and_unq_bypasses:
        with pytest.raises(SqlGuardError, match="Cartesian product guard"):
            validate_and_rewrite_sql(bad_sql)

    forbidden_func_queries = [
        "SELECT printf('%100000000s', 'x') FROM v_wafer_summary LIMIT 1",
        "SELECT format('{:>100000000}', 'x') FROM v_wafer_summary LIMIT 1",
        "SELECT space(100000000) FROM v_wafer_summary LIMIT 1",
        "SELECT which_secret('s3://bucket', 's3') FROM v_wafer_summary LIMIT 1",
    ]
    for bad_fn_sql in forbidden_func_queries:
        with pytest.raises(SqlGuardError, match="Forbidden"):
            validate_and_rewrite_sql(bad_fn_sql)

    # 4. Positive real DuckDB execution: valid 3-way JOIN, self-join, CTE join, unqualified cross-view & composite key
    ddb_path = tmp_path / "r80_sql_guard.duckdb"
    conn = duckdb.connect(str(ddb_path))
    conn.execute(
        """
        CREATE TABLE wafers (wafer_id VARCHAR, lot_id VARCHAR, slot_no INTEGER, yield_pct DOUBLE, created_date VARCHAR);
        CREATE TABLE lot_routing (lot_id VARCHAR, wafer_id VARCHAR, step_seq INTEGER, step_id VARCHAR, tool_id VARCHAR, chamber_id VARCHAR);
        CREATE TABLE tool_history (stat_date VARCHAR, step_id VARCHAR, tool_id VARCHAR, chamber_id VARCHAR, avg_yield_pct DOUBLE);
        CREATE TABLE wat_metrics (wafer_id VARCHAR, lot_id VARCHAR, contact_res_ohm DOUBLE);
        CREATE VIEW v_wafer_summary AS SELECT * FROM wafers;
        CREATE VIEW v_lot_routing AS SELECT * FROM lot_routing;
        CREATE VIEW v_tool_history AS SELECT * FROM tool_history;
        CREATE VIEW v_wat_metrics AS SELECT * FROM wat_metrics;
        INSERT INTO wafers VALUES ('W1', 'L1', 10, 80.5, '2026-12-27');
        INSERT INTO lot_routing VALUES ('L1', 'W1', 10, 'ETCH_MAIN', 'ETCH-03', 'CH-B');
        INSERT INTO tool_history VALUES ('2026-12-27', 'ETCH_MAIN', 'ETCH-03', 'CH-B', 81.0);
        INSERT INTO wat_metrics VALUES ('W1', 'L1', 19.2);
        """
    )
    conn.close()
    ddb = YmsDuckDBStore(ddb_path)

    valid_r80_queries = [
        "SELECT w.wafer_id, r.chamber_id, m.contact_res_ohm FROM v_wafer_summary w JOIN v_lot_routing r ON w.wafer_id = r.wafer_id JOIN v_wat_metrics m ON w.wafer_id = m.wafer_id",
        "SELECT a.wafer_id, b.chamber_id FROM v_lot_routing a JOIN v_lot_routing b ON a.wafer_id = b.wafer_id",
        "WITH c AS (SELECT wafer_id, lot_id FROM v_wafer_summary) SELECT c.wafer_id, m.contact_res_ohm FROM c JOIN v_wat_metrics m ON c.wafer_id = m.wafer_id",
        "SELECT w.wafer_id, h.avg_yield_pct FROM v_wafer_summary w JOIN v_tool_history h ON created_date = stat_date",
        "SELECT w.wafer_id, r.chamber_id FROM v_wafer_summary w JOIN v_lot_routing r ON w.slot_no = step_seq",
        "SELECT r.wafer_id, h.avg_yield_pct FROM v_lot_routing r JOIN v_tool_history h ON (r.step_id || '-' || r.tool_id) = (h.step_id || '-' || h.tool_id)",
    ]
    for q in valid_r80_queries:
        res = ddb.execute_readonly_sql(q)
        assert res["row_count"] == 1, f"Valid Round 80 SQL query failed: {q}"


def test_round83_p1_30_restore_non_confirmed_guard_and_corrupt_duckdb_upload_degradation(
    tmp_path,
    monkeypatch,
) -> None:
    """Round 83 (YMS-P1-30): block restore_verified_case when zero backing analyses are confirmed & degrade lot-bound CSV uploads on duckdb.Error."""
    from dataclasses import replace
    import sqlite3
    import duckdb
    from app.config import get_settings
    from app.db.sqlite_store import ReviewStateError

    db_path = tmp_path / "r83_p1_30.db"
    sdb = YmsSqliteStore(db_path)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    def _seed(aid: str, pattern: str = "Edge-Ring", chamber: str = "CH-B", status: str = "pending_review") -> None:
        sdb.save_analysis(
            analysis_id=aid,
            wafer_id="LOT-202612-01-W01",
            lot_id="LOT-202612-01",
            vision_route="onnx_only",
            final_pattern=pattern,
            yield_pct=79.5,
            status=status,
            report={
                "defect_pattern": pattern,
                "executive_summary": f"{aid} {chamber} 缺陷分析摘要",
                "root_cause_hypotheses": [
                    {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": chamber}
                ],
                "eight_d_draft": {"d5_corrective_actions": [f"维护 {chamber} 聚焦环"]},
            },
            trace=[],
            usage={},
        )

    # 1a. Negative: backing analysis overwritten to pending_review -> restore MUST fail (409) & stay revoked
    _seed("ANA-R83-PEND", chamber="CH-P")
    cid_pend = sdb.submit_review("ANA-R83-PEND", decision="confirmed")["case_id"]
    assert cid_pend is not None
    sdb.revoke_verified_case(cid_pend, reason="人工复核暂停")
    _seed("ANA-R83-PEND", chamber="CH-P", status="pending_review")

    with pytest.raises(ReviewStateError, match="pending_review"):
        sdb.restore_verified_case(cid_pend)
    resp_pend = client.post(f"/api/yms/cases/{cid_pend}/restore")
    assert resp_pend.status_code == 409
    assert "pending_review" in resp_pend.json()["detail"]

    # 1b. Negative: backing analysis changed to fast_pass -> restore MUST fail (409)
    _seed("ANA-R83-FAST", chamber="CH-F")
    cid_fast = sdb.submit_review("ANA-R83-FAST", decision="confirmed")["case_id"]
    assert cid_fast is not None
    sdb.revoke_verified_case(cid_fast, reason="误沉淀")
    _seed("ANA-R83-FAST", chamber="CH-F", status="fast_pass")

    resp_fast = client.post(f"/api/yms/cases/{cid_fast}/restore")
    assert resp_fast.status_code == 409
    assert "fast_pass" in resp_fast.json()["detail"]

    # 1c. Negative: orphan case whose backing analysis row was deleted from analyses -> restore MUST fail (409)
    _seed("ANA-R83-ORPHAN", chamber="CH-O")
    cid_orphan = sdb.submit_review("ANA-R83-ORPHAN", decision="confirmed")["case_id"]
    assert cid_orphan is not None
    sdb.revoke_verified_case(cid_orphan, reason="孤儿记录")
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("DELETE FROM analyses WHERE analysis_id = ?", ("ANA-R83-ORPHAN",))
        conn.commit()

    resp_orphan = client.post(f"/api/yms/cases/{cid_orphan}/restore")
    assert resp_orphan.status_code == 409
    assert "confirmed" in resp_orphan.json()["detail"]

    # 1d. Negative: rejected backing analysis preserves PITFALL-* 409 message
    _seed("ANA-R83-REJ", chamber="CH-R")
    cid_rej = sdb.submit_review("ANA-R83-REJ", decision="confirmed")["case_id"]
    assert cid_rej is not None
    sdb.submit_review("ANA-R83-REJ", decision="rejected", rejection_reason="视觉误判")
    resp_rej = client.post(f"/api/yms/cases/{cid_rej}/restore")
    assert resp_rej.status_code == 409
    assert "PITFALL" in resp_rej.json()["detail"]

    # Read-back: all 4 blocked cases remain revoked (zero active pollution)
    cases_blocked = client.get("/api/yms/cases?status=all").json()
    assert cases_blocked["active_count"] == 0
    assert cases_blocked["revoked_count"] == 4

    # 1e. Boundary + Write -> Read-Back: merged case with 1 confirmed + 1 pending_review + 1 ghost link
    #     restores cleanly, prunes non-confirmed/ghost links, and sets exact hit_count=1 & confirmed owner
    _seed("ANA-R83-MIX-1", chamber="CH-M")
    _seed("ANA-R83-MIX-2", chamber="CH-M")
    cid_mix = sdb.submit_review("ANA-R83-MIX-1", decision="confirmed")["case_id"]
    r_mix2 = sdb.submit_review("ANA-R83-MIX-2", decision="confirmed")
    assert cid_mix is not None and r_mix2["case_id"] == cid_mix and r_mix2["merged"] is True
    sdb.revoke_verified_case(cid_mix, reason="混合状态复查")
    with sqlite3.connect(str(db_path)) as conn:
        # Reset owner ANA-R83-MIX-2 back to pending_review while keeping stale link + injecting ghost link
        conn.execute("UPDATE analyses SET status = 'pending_review' WHERE analysis_id = ?", ("ANA-R83-MIX-2",))
        conn.execute(
            "INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at) VALUES (?, ?, ?)",
            (cid_mix, "ANA-R83-GHOST", "2026-12-27T00:00:00+00:00"),
        )
        conn.commit()

    resp_mix_restore = client.post(f"/api/yms/cases/{cid_mix}/restore")
    assert resp_mix_restore.status_code == 200
    restored = resp_mix_restore.json()["case"]
    assert restored["status"] == "active"
    assert restored["hit_count"] == 1
    assert restored["analysis_id"] == "ANA-R83-MIX-1"
    with sqlite3.connect(str(db_path)) as conn:
        rem_links = [
            r[0]
            for r in conn.execute(
                "SELECT analysis_id FROM verified_case_analyses WHERE case_id = ?",
                (cid_mix,),
            ).fetchall()
        ]
    assert rem_links == ["ANA-R83-MIX-1"]
    assert client.get("/api/yms/cases?status=all").json()["active_count"] == 1
    assert client.get("/api/yms/analyses/ANA-R83-MIX-1").json()["linked_case_id"] == cid_mix

    # 1f. Boundary: 6-hex UUID collision on verified_cases.case_id retries cleanly instead of raising IntegrityError
    import app.db.sqlite_store as sqlite_mod

    colliding_hex = cid_mix.removeprefix("CASE-").lower()
    uuid_seq = iter([SimpleNamespace(hex=colliding_hex + "0" * 26), SimpleNamespace(hex="abcdef1234567890" * 2)])
    monkeypatch.setattr(sqlite_mod.uuid, "uuid4", lambda: next(uuid_seq))
    _seed("ANA-R83-COLLIDE", chamber="CH-COL")
    r_col = sdb.submit_review("ANA-R83-COLLIDE", decision="confirmed")
    assert r_col["case_id"] == "CASE-ABCDEF"
    assert r_col["case_id"] != cid_mix
    monkeypatch.undo()
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)

    # 2. Corrupted / 0-byte / empty-schema DuckDB graceful degradation on lot_id-bound CSV upload
    csv_ring = "\n".join(
        ",".join("2" if (r in (0, 7) or c in (0, 7)) else "1" for c in range(8))
        for r in range(8)
    )

    zero_ddb_path = tmp_path / "r83_zero.duckdb"
    zero_ddb_path.write_bytes(b"")

    garbage_ddb_path = tmp_path / "r83_garbage.duckdb"
    garbage_ddb_path.write_bytes(b"corrupted-not-a-valid-duckdb-header-payload" * 8)

    empty_schema_ddb_path = tmp_path / "r83_empty_schema.duckdb"
    empty_conn = duckdb.connect(str(empty_schema_ddb_path))
    empty_conn.execute("CREATE TABLE unrelated_dummy (id INTEGER)")
    empty_conn.close()

    def _reject_nan(token: str) -> None:
        raise ValueError(f"Non-RFC8259 token: {token}")

    for label, bad_ddb_path in (
        ("zero", zero_ddb_path),
        ("garbage", garbage_ddb_path),
        ("empty_schema", empty_schema_ddb_path),
    ):
        bad_ddb = YmsDuckDBStore(bad_ddb_path)
        assert bad_ddb.is_ready() is False, f"{label} DuckDB must not report is_ready=True"

        bad_cfg = replace(
            get_settings(),
            duckdb_path=bad_ddb_path,
            sqlite_path=db_path,
            deepseek_api_key="",
            vlm_api_key="",
            vision_vlm_enabled=False,
        )
        monkeypatch.setattr(main_mod, "get_settings", lambda c=bad_cfg: c)
        monkeypatch.setattr(main_mod.YmsDuckDBStore, "from_settings", lambda _c=None, d=bad_ddb: d)

        # Catalog wafer stream still fails cleanly with HTTP 503
        cat_503 = client.post("/api/yms/analyses/stream", json={"wafer_id": "LOT-202612-01-W01"})
        assert cat_503.status_code == 503, f"Expected 503 for catalog wafer on {label} DuckDB"

        # Lot-bound CSV upload gracefully degrades without event: error and persists full read-back record
        with client.stream(
            "POST",
            "/api/yms/analyses/stream",
            json={
                "csv_text": csv_ring,
                "lot_id": "LOT-202612-01",
                "wafer_id": f"CSV-{label.upper()}-W1",
                "force_deep": True,
            },
        ) as resp_stream:
            assert resp_stream.status_code == 200
            raw_sse = "".join(resp_stream.iter_text())

        assert "event: error" not in raw_sse, f"Unexpected SSE error on {label} DuckDB: {raw_sse}"
        assert "event: done" in raw_sse
        comm_evt = None
        done_evt = None
        for block in raw_sse.split("\n\n"):
            evt_name = ""
            data_str = ""
            for ln in block.splitlines():
                if ln.startswith("event: "):
                    evt_name = ln[7:].strip()
                elif ln.startswith("data: "):
                    data_str = ln[6:]
            if data_str:
                parsed_data = json.loads(data_str, parse_constant=_reject_nan)
                if evt_name == "commonality":
                    comm_evt = parsed_data
                elif evt_name == "done":
                    done_evt = parsed_data

        assert comm_evt is not None and comm_evt.get("duckdb_unavailable") is True
        assert comm_evt.get("suspects") == []
        assert done_evt is not None
        aid = done_evt["analysis_id"]
        rb = client.get(f"/api/yms/analyses/{aid}")
        assert rb.status_code == 200
        rb_json = rb.json()
        assert rb_json["lot_id"] == "LOT-202612-01"
        assert rb_json["report"]["defect_pattern"]
        assert rb_json["report"]["executive_summary"]
        assert rb_json["report"]["root_cause_hypotheses"] == []

    # 3. Contrast: catalog wafer (include_wafer_snapshot=False) calling stream_yms_analysis directly still raises duckdb.Error
    corrupt_ddb = YmsDuckDBStore(garbage_ddb_path)
    corrupt_cfg = replace(
        get_settings(),
        duckdb_path=garbage_ddb_path,
        sqlite_path=db_path,
        deepseek_api_key="",
        vlm_api_key="",
        vision_vlm_enabled=False,
    )
    wm_small = np.array([[2, 2, 2, 2], [2, 1, 1, 2], [2, 1, 1, 2], [2, 2, 2, 2]], dtype=np.uint8)

    async def _run_catalog_on_corrupt():
        async for _evt in graph_mod.stream_yms_analysis(
            wafer_map=wm_small,
            wafer_id="LOT-202612-01-W01",
            lot_id="LOT-202612-01",
            force_deep=True,
            include_wafer_snapshot=False,
            settings=corrupt_cfg,
            duckdb_store=corrupt_ddb,
            sqlite_store=sdb,
        ):
            pass

    with pytest.raises(duckdb.Error):
        asyncio.run(_run_catalog_on_corrupt())

    # 4. LLM-enabled CSV upload with bound lot_id against corrupt DuckDB passes duckdb_unavailable=True in user_context
    captured_ctx: dict = {}

    async def _fake_llm_corrupt(messages, settings, with_tools=True, json_mode=False):
        ctx_raw = messages[1]["content"].split("：\n", 1)[1]
        captured_ctx.update(json.loads(ctx_raw, parse_constant=_reject_nan))
        rep = {
            "defect_pattern": "Edge-Ring",
            "is_composite": False,
            "severity": "high",
            "executive_summary": "DuckDB 暂不可用，仅基于晶圆图视觉特征判定 Edge-Ring，暂不归因机台。",
            "root_cause_hypotheses": [],
            "cited_evidence_ids": ["ONNX-01"],
            "eight_d_draft": {
                "d2_problem": "单晶圆边缘环失效。",
                "d3_containment": ["待分析库恢复后补查批次过站路由。"],
                "d4_root_cause": "分析库暂不可用，缺少共性与过站上下文。",
                "d5_corrective_actions": ["修复分析库后复核批次腔室分布。"],
                "d6_verification": ["恢复后抽检确认良率趋势。"],
            },
        }
        return {
            "choices": [{"message": {"content": json.dumps(rep, ensure_ascii=False), "tool_calls": None}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 25, "total_tokens": 55},
        }

    llm_corrupt_cfg = replace(corrupt_cfg, deepseek_api_key="test-key", max_daily_llm_calls=10)
    monkeypatch.setattr(graph_mod, "_call_deepseek_chat", _fake_llm_corrupt)

    async def _run_upload_with_llm():
        evts = []
        async for evt in graph_mod.stream_yms_analysis(
            wafer_map=wm_small,
            wafer_id="CSV-LLM-CORRUPT",
            lot_id="LOT-202612-01",
            force_deep=True,
            include_wafer_snapshot=True,
            settings=llm_corrupt_cfg,
            duckdb_store=corrupt_ddb,
            sqlite_store=sdb,
        ):
            evts.append(evt)
        return evts

    llm_evts = asyncio.run(_run_upload_with_llm())
    assert captured_ctx["commonality_summary"]["duckdb_unavailable"] is True
    done_llm = next(e["data"] for e in llm_evts if e["event"] == "done")
    assert done_llm["report"]["root_cause_hypotheses"] == []
    assert done_llm["commonality"]["duckdb_unavailable"] is True


def test_round89_perspective_b_sql_join_tautology_fdc_revoke_race_sqlite_immediate_and_llm_tool_protocol(
    tmp_path, monkeypatch
) -> None:
    """Round 89 (Perspective B): block tautological JOIN ON bypasses, serialize concurrent FDC revoke/restore,
    harden SQLite revoke BEGIN IMMEDIATE + ghost-link pruning, and normalize malformed LLM tool_calls & oversized tool JSON."""
    from dataclasses import replace
    import sqlite3

    from app.config import get_settings

    # 1. SQL Guard: reject tautological / boolean / CASE / zero-fold / constant-COALESCE Cartesian JOIN ON bypasses
    tautological_join_sqls = [
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON (a.wafer_id IS NOT NULL) = (b.wafer_id IS NOT NULL)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON (a.slot_no >= 0) = (b.step_seq >= 0)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON (CASE WHEN a.wafer_id IS NOT NULL THEN 1 ELSE 1 END) = (CASE WHEN b.wafer_id IS NOT NULL THEN 1 ELSE 1 END)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON IF(a.wafer_id IS NOT NULL, 1, 1) = IF(b.wafer_id IS NOT NULL, 1, 1)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON (0 * a.slot_no) = (0 * b.step_seq)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON (a.slot_no - a.slot_no) = (b.step_seq - b.step_seq)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON COALESCE('x', a.wafer_id) = COALESCE('x', b.wafer_id)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON (a.wafer_id = a.wafer_id) = (b.wafer_id = b.wafer_id)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON COALESCE(a.wafer_id IS NOT NULL, TRUE) = COALESCE(b.wafer_id IS NOT NULL, TRUE)",
    ]
    for bad_sql in tautological_join_sqls:
        with pytest.raises(SqlGuardError):
            validate_and_rewrite_sql(bad_sql)

    # Positive sanity: legitimate equi-joins (bare cols, LOWER/TRIM, CAST, non-constant COALESCE, concat, slot offset) pass & execute
    benign_join_sqls = [
        "SELECT a.wafer_id, b.chamber_id FROM v_wafer_summary a JOIN v_lot_routing b ON a.wafer_id = b.wafer_id LIMIT 5",
        "SELECT a.wafer_id, b.chamber_id FROM v_wafer_summary a JOIN v_lot_routing b ON LOWER(TRIM(a.wafer_id)) = LOWER(TRIM(b.wafer_id)) LIMIT 5",
        "SELECT r.step_id, h.avg_yield_pct FROM v_lot_routing r JOIN v_tool_history h ON COALESCE(r.chamber_id, '') = COALESCE(h.chamber_id, '') AND r.tool_id = h.tool_id LIMIT 5",
        "SELECT r.wafer_id, h.avg_yield_pct FROM v_lot_routing r JOIN v_tool_history h ON r.step_id || ':' || r.tool_id = h.step_id || ':' || h.tool_id LIMIT 5",
        "SELECT a.wafer_id, b.wafer_id AS next_wid FROM v_wafer_summary a JOIN v_wafer_summary b ON a.lot_id = b.lot_id AND a.slot_no + 1 = b.slot_no LIMIT 5",
        "SELECT a.wafer_id, h.avg_yield_pct FROM v_wafer_summary a JOIN v_tool_history h ON CAST(a.created_date AS DATE) = CAST(h.stat_date AS DATE) LIMIT 5",
    ]
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    for ok_sql in benign_join_sqls:
        validated = validate_and_rewrite_sql(ok_sql, max_limit=10)
        assert validated.enforced_limit == 5
        exec_res = ddb.execute_readonly_sql(ok_sql, max_limit=10)
        assert isinstance(exec_res["rows"], list)

    # 2. Concurrent FDC case revoke race protection (zero archive loss) + BFF proxy response header stripping
    db_path = tmp_path / "r89_boundary.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(
        get_settings(),
        sqlite_path=db_path,
        fdc_base_url="http://fdc.invalid:8001",
        fdc_admin_api_key="fdc-secret-key",
        deepseek_api_key="sk-test-r89",
        vlm_api_key="",
        vision_vlm_enabled=False,
        max_daily_llm_calls=20,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)

    remote_chunks: dict[str, dict] = {
        "case-r89-race": {
            "chunk_id": "case-r89-race",
            "title": "RF 匹配器瞬态反射案例",
            "subsystem": "rf_match",
            "text": "反射功率超过阈值并伴随 Vat Valve 漂移。",
        }
    }

    class _FakeResp:
        def __init__(self, status_code: int, payload=None, text: str = "", headers: dict | None = None) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text
            self.headers = headers or {"content-type": "application/json"}
            self.content = (
                json.dumps(payload, ensure_ascii=False).encode("utf-8")
                if payload is not None
                else text.encode("utf-8")
            )

        def json(self):
            return self._payload

    class _ConcurrentFdcAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, **kwargs):
            await asyncio.sleep(0.02)
            return _FakeResp(200, list(remote_chunks.values()))

        async def delete(self, url: str, headers=None, **kwargs):
            await asyncio.sleep(0.03)
            cid = url.rsplit("/", 1)[-1]
            if cid in remote_chunks:
                remote_chunks.pop(cid)
                return _FakeResp(200, {"deleted": cid})
            return _FakeResp(404, {"detail": "not found"}, text="not found")

        async def post(self, url: str, headers=None, json=None, **kwargs):
            await asyncio.sleep(0.02)
            if isinstance(json, dict) and json.get("chunk_id"):
                remote_chunks[json["chunk_id"]] = {
                    "chunk_id": json["chunk_id"],
                    "title": json.get("title", ""),
                    "subsystem": json.get("subsystem", "vacuum_pressure"),
                    "text": json.get("body", ""),
                }
            return _FakeResp(201, {"created": True})

        async def request(self, method: str, url: str, headers=None, content=None, **kwargs):
            return _FakeResp(
                200,
                {"ok": True},
                headers={
                    "content-type": "application/json",
                    "set-cookie": "fdc_session=evil; Path=/",
                    "access-control-allow-origin": "*",
                    "access-control-allow-credentials": "true",
                    "keep-alive": "timeout=5",
                    "x-custom-safe": "kept",
                },
            )

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _ConcurrentFdcAsyncClient)

    async def _run_concurrent_revokes():
        fake_req = SimpleNamespace(
            headers={"host": "testserver"},
            url=SimpleNamespace(netloc="testserver", scheme="http"),
        )
        body = main_mod.CaseRevokeRequest(reason="并发防丢测试")
        return await asyncio.gather(
            main_mod.hub_fdc_revoke_case("case-r89-race", body, fake_req),  # type: ignore[arg-type]
            main_mod.hub_fdc_revoke_case("case-r89-race", body, fake_req),  # type: ignore[arg-type]
            return_exceptions=True,
        )

    race_results = asyncio.run(_run_concurrent_revokes())
    ok_res = [r for r in race_results if isinstance(r, dict)]
    err_res = [r for r in race_results if isinstance(r, main_mod.HTTPException)]
    assert len(ok_res) == 1
    assert len(err_res) == 1 and err_res[0].status_code == 404
    assert "case-r89-race" not in remote_chunks

    # Critical Write -> Read-Back: archive MUST remain intact (NOT wiped by 2nd request rollback) & restore cleanly
    archived = sdb.get_archived_fdc_case("case-r89-race")
    assert archived is not None and archived["status"] == "revoked"
    assert "反射功率" in archived["body"]

    client = TestClient(app)
    restore_resp = client.post("/api/hub/fdc/cases/case-r89-race/restore")
    assert restore_resp.status_code == 200
    assert "case-r89-race" in remote_chunks
    assert sdb.get_archived_fdc_case("case-r89-race")["status"] == "active"

    # Lock table eviction bound: >256 distinct chunk_ids never grow unboundedly
    async def _check_lock_bound() -> int:
        loop = asyncio.get_running_loop()
        for i in range(320):
            main_mod._get_fdc_case_mutation_lock(f"case-evict-{i}")
        return len(main_mod._FDC_CASE_MUTATION_LOCKS[loop])

    assert asyncio.run(_check_lock_bound()) <= 256

    # BFF reverse proxy strips upstream Set-Cookie, Access-Control-*, and hop-by-hop headers
    proxy_resp = client.get("/fdc-proxy/api/settings")
    assert proxy_resp.status_code == 200
    hdrs_low = {k.lower(): v for k, v in proxy_resp.headers.items()}
    assert "set-cookie" not in hdrs_low
    assert "keep-alive" not in hdrs_low
    assert "access-control-allow-credentials" not in hdrs_low
    assert hdrs_low.get("x-custom-safe") == "kept"

    # 3. SQLite revoke_verified_case BEGIN IMMEDIATE concurrency + None reason + submit_review ghost-link pruning
    def _seed_r89(aid: str, chamber: str = "CH-B") -> None:
        sdb.save_analysis(
            analysis_id=aid,
            wafer_id="LOT-202612-01-W01",
            lot_id="LOT-202612-01",
            vision_route="onnx_only",
            final_pattern="Edge-Ring",
            yield_pct=80.0,
            status="pending_review",
            report={
                "defect_pattern": "Edge-Ring",
                "executive_summary": f"{aid} 聚焦环边缘环失效",
                "root_cause_hypotheses": [
                    {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": chamber}
                ],
                "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
            },
            trace=[],
            usage={},
        )

    _seed_r89("ANA-R89-1", chamber="CH-G")
    _seed_r89("ANA-R89-2", chamber="CH-G")
    cid_g = sdb.submit_review("ANA-R89-1", decision="confirmed")["case_id"]
    assert cid_g is not None

    # Inject ghost/orphan & non-confirmed links into verified_case_analyses
    _seed_r89("ANA-R89-PEND", chamber="CH-G")
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at) VALUES (?, ?, ?)",
            (cid_g, "ANA-R89-GHOST", "2026-12-27T00:00:00+00:00"),
        )
        conn.execute(
            "INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at) VALUES (?, ?, ?)",
            (cid_g, "ANA-R89-PEND", "2026-12-27T00:00:00+00:00"),
        )
        conn.commit()

    # Merging ANA-R89-2 prunes ghost + pending links and sets exact hit_count == 2 (not 4)
    merge_res = sdb.submit_review("ANA-R89-2", decision="confirmed")
    assert merge_res["case_id"] == cid_g and merge_res["merged"] is True
    active_g = next(c for c in sdb.list_verified_cases(status="active") if c["case_id"] == cid_g)
    assert active_g["hit_count"] == 2

    # Revoke with None reason safely uses default, then inject ghost link again and re-confirm ANA-R89-1
    rev_g = sdb.revoke_verified_case(cid_g, reason=None)
    assert rev_g["status"] == "revoked"
    assert rev_g["revoked_reason"] == "误操作或结论已过时"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at) VALUES (?, ?, ?)",
            (cid_g, "ANA-R89-GHOST-2", "2026-12-27T00:00:00+00:00"),
        )
        conn.commit()
    reconf_g = sdb.submit_review("ANA-R89-1", decision="confirmed")
    assert reconf_g["case_id"] == cid_g
    active_g2 = next(c for c in sdb.list_verified_cases(status="active") if c["case_id"] == cid_g)
    assert active_g2["hit_count"] == 2

    # Concurrent revoke_verified_case + submit_review under ThreadPoolExecutor never raises database is locked
    for idx in range(6):
        _seed_r89(f"ANA-R89-CONC-{idx}", chamber=f"CH-C{idx % 2}")

    def _conc_worker(idx: int) -> str:
        ws = YmsSqliteStore(db_path)
        if idx % 2 == 0:
            ws.submit_review(f"ANA-R89-CONC-{idx}", decision="confirmed")
            return "confirmed"
        ws.revoke_verified_case(cid_g, reason=f"并发作废-{idx}")
        return "revoked"

    with ThreadPoolExecutor(max_workers=6) as pool:
        conc_outcomes = list(pool.map(_conc_worker, range(6)))
    assert len(conc_outcomes) == 6

    # 4. Graph LLM protocol normalization (malformed tool_calls) + _format_tool_result_for_llm NaN/max_chars guard
    def _reject_nan(token: str) -> None:
        raise ValueError(f"Non-RFC8259 constant: {token}")

    dirty_payload = {
        "ok": True,
        "evidence_id": "SQL-01",
        "purpose": "验证 NaN 与超长字段",
        "nan_val": float("nan"),
        "inf_val": float("inf"),
        "np_val": np.float32(12.5),
        "giant_cell": "X" * 10000,
    }
    formatted = graph_mod._format_tool_result_for_llm(dirty_payload, max_chars=500)
    assert len(formatted) <= 4800
    parsed_fmt = json.loads(formatted, parse_constant=_reject_nan)
    assert parsed_fmt["ok"] is True
    assert parsed_fmt["evidence_id"] == "SQL-01"
    assert parsed_fmt["nan_val"] is None and parsed_fmt["inf_val"] is None
    assert abs(parsed_fmt["np_val"] - 12.5) < 1e-4
    assert parsed_fmt["fields_truncated"] is True
    assert len(parsed_fmt["giant_cell"]) < 300

    # Pathological 400-key payload hits final hard cap while preserving valid RFC 8259 JSON & evidence_id
    pathological = {"ok": True, "evidence_id": "SQL-02", **{f"k_{i}": f"v_{i}_" + "A" * 20 for i in range(400)}}
    formatted_huge = graph_mod._format_tool_result_for_llm(pathological, max_chars=500)
    assert len(formatted_huge) <= 4800
    parsed_huge = json.loads(formatted_huge, parse_constant=_reject_nan)
    assert parsed_huge["ok"] is True
    assert parsed_huge["evidence_id"] == "SQL-02"
    assert parsed_huge["truncated"] is True

    # End-to-end stream_yms_analysis with malformed assistant tool_calls (missing role, missing id, non-dict item, dict args)
    captured_step2_messages: list[dict] = []
    call_idx = 0

    async def _fake_malformed_tc_llm(messages, settings, with_tools=True, json_mode=False):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return {
                "choices": [
                    {
                        "message": {
                            # Intentionally omit "role", omit "id" on first tool_call, pass dict arguments, and include non-dict noise
                            "content": None,
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "search_yms_knowledge",
                                        "arguments": {"query": "Edge-Ring 聚焦环", "defect_type": "Edge-Ring"},
                                    }
                                },
                                "corrupted-non-dict-tool-call",
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
            }
        captured_step2_messages.extend(json.loads(json.dumps(messages, ensure_ascii=False)))
        rep = {
            "defect_pattern": "Edge-Ring",
            "is_composite": False,
            "severity": "high",
            "executive_summary": "晶圆边缘环失效，独立上传无过站路由不强行归因机台。",
            "root_cause_hypotheses": [],
            "cited_evidence_ids": ["ONNX-01", "KB-01"],
            "eight_d_draft": {
                "d2_problem": "边缘环失效。",
                "d3_containment": ["隔离当前上传晶圆待复核。"],
                "d4_root_cause": "疑似聚焦环磨损引起边缘环失效，需补充 MES 路由。",
                "d5_corrective_actions": ["核查对应刻蚀腔室聚焦环 RF 时长。"],
                "d6_verification": ["追踪控片良率恢复 >= 96%。"],
            },
        }
        return {
            "choices": [{"message": {"role": "assistant", "content": json.dumps(rep, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
        }

    monkeypatch.setattr(graph_mod, "_call_deepseek_chat", _fake_malformed_tc_llm)
    wm = np.array([[2, 2, 2, 2], [2, 1, 1, 2], [2, 1, 1, 2], [2, 2, 2, 2]], dtype=np.uint8)

    async def _run_malformed_tc_stream():
        evts = []
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=wm,
            wafer_id="R89-MALFORMED-TC",
            lot_id="CUSTOM_UPLOAD",
            force_deep=True,
            include_wafer_snapshot=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            evts.append(ev)
        return evts

    evts = asyncio.run(_run_malformed_tc_stream())
    done_evt = next(e["data"] for e in evts if e["event"] == "done")
    assert done_evt["report"]["generation_mode"].startswith("deepseek_verified:")

    # Verify Step 2 assistant tool_calls and subsequent tool messages match OpenAI protocol 1:1
    asst_msgs = [m for m in captured_step2_messages if m.get("role") == "assistant"]
    tool_msgs = [m for m in captured_step2_messages if m.get("role") == "tool"]
    assert len(asst_msgs) == 1
    assert len(asst_msgs[0]["tool_calls"]) == 2
    assert len(tool_msgs) == 2
    for tc_item, tool_reply in zip(asst_msgs[0]["tool_calls"], tool_msgs):
        assert tc_item["type"] == "function"
        assert tc_item["id"] == tool_reply["tool_call_id"]
        assert isinstance(tc_item["function"]["arguments"], str)
        json.loads(tool_reply["content"], parse_constant=_reject_nan)
    assert sdb.get_analysis(done_evt["analysis_id"]) is not None


def test_round91_p0_11_sql_lossy_unnest_bypass_json_depth_and_fdc_revoke_timeout_archive(
    tmp_path, monkeypatch
) -> None:
    """Round 91 (YMS-P0-11): block zero-length/lossy/NullSafeEQ/unqualified-subquery/UNNEST SQL bypasses,
    harden deep-nested JSON RecursionError guards in utils & /api/yms/analyses/stream, and protect
    write-ahead FDC case archive on ambiguous DELETE timeout/5xx via upstream reconciliation."""
    from dataclasses import replace

    from app.config import get_settings
    from app.utils import exceeds_json_nesting_depth, extract_json_object, sanitize_json_value

    # 1. SQL Guard: block zero-length LEFT/RIGHT/SUBSTRING, lossy TRY_CAST/BOOL CAST/const STRFTIME,
    #    NullSafeEQ, unqualified CTE/subquery columns, and UNNEST/LATERAL row-amplification bypasses
    blocked_r91_sqls = [
        # Zero-length / negative / out-of-range string slicing & lossy TRIM
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON LEFT(a.wafer_id, 0) = LEFT(b.wafer_id, 0)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON RIGHT(a.wafer_id, 0) = RIGHT(b.wafer_id, 0)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON LEFT(a.wafer_id, -2) = LEFT(b.wafer_id, -2)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON SUBSTRING(a.wafer_id, 1, 0) = SUBSTRING(b.wafer_id, 1, 0)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON SUBSTR(a.wafer_id, 1, -1) = SUBSTR(b.wafer_id, 1, -1)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON SUBSTRING(a.wafer_id, 0, 1) = SUBSTRING(b.wafer_id, 0, 1)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON SUBSTRING(a.wafer_id, 200, 5) = SUBSTRING(b.wafer_id, 200, 5)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON TRIM(a.wafer_id, a.wafer_id) = TRIM(b.wafer_id, b.wafer_id)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON TRIM(a.wafer_id, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_') = TRIM(b.wafer_id, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_')",
        # Lossy TRY_CAST / BOOLEAN CAST / VARCHAR(0) / constant STRFTIME / coarse DATE_TRUNC
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON TRY_CAST(a.wafer_id AS INT) = TRY_CAST(b.wafer_id AS INT)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON COALESCE(TRY_CAST(a.wafer_id AS INT), 0) = COALESCE(TRY_CAST(b.wafer_id AS INT), 0)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON CAST(a.slot_no AS BOOLEAN) = CAST(b.step_seq AS BOOLEAN)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON a.slot_no::BOOL = b.step_seq::BOOL",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON CAST(a.slot_no AS LOGICAL) = CAST(b.step_seq AS LOGICAL)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON CAST(a.slot_no AS BIT) = CAST(b.step_seq AS BIT)",
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON CAST(a.slot_no AS DECIMAL(0, 0)) = CAST(b.step_seq AS DECIMAL(0, 0))",
        "SELECT a.wafer_id, h.avg_yield_pct FROM v_wafer_summary a JOIN v_tool_history h ON STRFTIME(CAST(a.created_date AS DATE), 'FIXED') = STRFTIME(CAST(h.stat_date AS DATE), 'FIXED')",
        "SELECT a.wafer_id, h.avg_yield_pct FROM v_wafer_summary a JOIN v_tool_history h ON STRFTIME(CAST(a.created_date AS DATE), '%%') = STRFTIME(CAST(h.stat_date AS DATE), '%%')",
        "SELECT a.wafer_id, h.avg_yield_pct FROM v_wafer_summary a JOIN v_tool_history h ON STRFTIME(CAST(a.created_date AS DATE), '%C') = STRFTIME(CAST(h.stat_date AS DATE), '%C')",
        "SELECT a.wafer_id, h.avg_yield_pct FROM v_wafer_summary a JOIN v_tool_history h ON DATE_TRUNC('century', CAST(a.created_date AS DATE)) = DATE_TRUNC('century', CAST(h.stat_date AS DATE))",
        # NullSafeEQ Cartesian explosion on nullable columns
        "SELECT a.wafer_id, b.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON a.wafer_id IS NOT DISTINCT FROM b.wafer_id",
        "SELECT a.tool_id, b.tool_id FROM v_tool_history a JOIN v_tool_history b ON a.pm_event IS NOT DISTINCT FROM b.pm_event",
        # Unqualified subquery / CTE column bypasses
        "SELECT a.wafer_id FROM v_wafer_summary a JOIN (SELECT wafer_id FROM v_lot_routing) b ON a.wafer_id = lot_id",
        "SELECT a.wafer_id FROM (SELECT wafer_id, lot_id FROM v_wafer_summary) a JOIN v_lot_routing b ON wafer_id = lot_id",
        "SELECT b.wafer_id FROM (SELECT 1 AS k FROM v_wafer_summary) a JOIN v_lot_routing b ON step_seq = b.step_seq",
        "WITH c AS (SELECT wafer_id, lot_id FROM v_wafer_summary) SELECT r.wafer_id FROM c JOIN v_lot_routing r ON r.wafer_id = step_seq",
        # UNNEST / LATERAL row amplification
        "SELECT UNNEST([1, 2, 3]) FROM v_wafer_summary",
        "SELECT UNNEST(string_split(wafer_id, '-')) FROM v_wafer_summary",
        "SELECT w.wafer_id, t.x FROM v_wafer_summary w JOIN UNNEST([1, 2, 3]) AS t(x) ON w.slot_no = t.x",
        "SELECT * FROM v_wafer_summary w, LATERAL (SELECT w.wafer_id) t",
    ]
    for bad_sql in blocked_r91_sqls:
        try:
            validate_and_rewrite_sql(bad_sql)
        except SqlGuardError:
            continue
        pytest.fail(f"Expected SqlGuardError for: {bad_sql}")

    # Positive real DuckDB execution: valid positive-length slicing, safe STRFTIME/DATE_TRUNC,
    # qualified subquery JOINs, and secondary IS NOT DISTINCT FROM paired with strict EQ
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    benign_r91_sqls = [
        "SELECT a.wafer_id, b.chamber_id FROM v_wafer_summary a JOIN v_lot_routing b ON LEFT(a.wafer_id, 13) = LEFT(b.wafer_id, 13) LIMIT 5",
        "SELECT a.wafer_id, b.chamber_id FROM v_wafer_summary a JOIN v_lot_routing b ON RIGHT(a.wafer_id, 3) = RIGHT(b.wafer_id, 3) LIMIT 5",
        "SELECT a.wafer_id, b.chamber_id FROM v_wafer_summary a JOIN v_lot_routing b ON SUBSTRING(a.wafer_id, 1, 13) = SUBSTRING(b.wafer_id, 1, 13) LIMIT 5",
        "SELECT a.wafer_id, h.avg_yield_pct FROM v_wafer_summary a JOIN v_tool_history h ON STRFTIME(CAST(a.created_date AS DATE), '%Y-%m-%d') = STRFTIME(CAST(h.stat_date AS DATE), '%Y-%m-%d') LIMIT 5",
        "SELECT a.wafer_id, h.avg_yield_pct FROM v_wafer_summary a JOIN v_tool_history h ON DATE_TRUNC('day', CAST(a.created_date AS DATE)) = DATE_TRUNC('day', CAST(h.stat_date AS DATE)) LIMIT 5",
        "SELECT a.wafer_id, b.chamber_id FROM v_wafer_summary a JOIN v_lot_routing b ON TRIM(a.wafer_id, ' ') = TRIM(b.wafer_id, ' ') LIMIT 5",
        "SELECT a.wafer_id FROM v_wafer_summary a JOIN (SELECT wafer_id FROM v_lot_routing) b ON a.wafer_id = b.wafer_id LIMIT 5",
        "SELECT a.wafer_id, b.chamber_id FROM v_wafer_summary a JOIN v_lot_routing b ON a.wafer_id = b.wafer_id AND a.lot_id IS NOT DISTINCT FROM b.lot_id LIMIT 5",
    ]
    for ok_sql in benign_r91_sqls:
        validated = validate_and_rewrite_sql(ok_sql, max_limit=10)
        assert validated.enforced_limit == 5
        exec_res = ddb.execute_readonly_sql(ok_sql, max_limit=10)
        assert isinstance(exec_res["rows"], list)

    # 2. Deep-nested JSON RecursionError hardening in app/utils.py and POST /api/yms/analyses/stream
    def _reject_nan(token: str) -> None:
        raise ValueError(f"Non-RFC8259 constant: {token}")

    deep_obj_json = '{"a":' * 1500 + '1' + '}' * 1500
    deep_arr_json = '[' * 1500 + ']' * 1500
    flat_braces_in_str = json.dumps({"csv_text": "{" * 300 + "\n1,2\n1,1\n"})
    assert exceeds_json_nesting_depth(deep_obj_json, max_depth=64) is True
    assert exceeds_json_nesting_depth(deep_arr_json, max_depth=64) is True
    assert exceeds_json_nesting_depth(flat_braces_in_str, max_depth=64) is False

    assert extract_json_object(deep_obj_json) is None
    assert extract_json_object("prefix " + "{" * 1500 + " suffix") is None
    assert extract_json_object('```json\n{"ok": true, "k": 1}\n```') == {"ok": True, "k": 1}

    # sanitize_json_value survives 2000-level nesting, circular references, and preserves legitimate shared DAG nodes
    deep_py_list: list = [float("nan")]
    for _ in range(2000):
        deep_py_list = [deep_py_list]
    sanitized_deep_list = sanitize_json_value(deep_py_list)
    json.loads(json.dumps(sanitized_deep_list, allow_nan=False), parse_constant=_reject_nan)

    deep_py_dict: dict = {"leaf": float("inf")}
    for _ in range(2000):
        deep_py_dict = {"n": deep_py_dict}
    sanitized_deep_dict = sanitize_json_value(deep_py_dict)
    json.loads(json.dumps(sanitized_deep_dict, allow_nan=False), parse_constant=_reject_nan)

    cyc_dict: dict = {"name": "root", "bad": float("nan")}
    cyc_dict["self"] = cyc_dict
    sanitized_cyc = sanitize_json_value(cyc_dict)
    assert sanitized_cyc["name"] == "root"
    assert sanitized_cyc["bad"] is None
    assert sanitized_cyc["self"] is None
    json.loads(json.dumps(sanitized_cyc, allow_nan=False), parse_constant=_reject_nan)

    shared_leaf = {"v": float("nan"), "cnt": np.int64(7)}
    dag_obj = {"left": shared_leaf, "right": shared_leaf}
    sanitized_dag = sanitize_json_value(dag_obj)
    assert sanitized_dag == {"left": {"v": None, "cnt": 7}, "right": {"v": None, "cnt": 7}}

    db_path = tmp_path / "r91_p0_11.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(
        get_settings(),
        sqlite_path=db_path,
        fdc_base_url="http://fdc.invalid:8001",
        fdc_admin_api_key="fdc-secret-r91",
        deepseek_api_key="",
        vlm_api_key="",
        vision_vlm_enabled=False,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    client = TestClient(app)

    for deep_payload in (deep_obj_json.encode("utf-8"), deep_arr_json.encode("utf-8")):
        r_deep = client.post(
            "/api/yms/analyses/stream",
            content=deep_payload,
            headers={"content-type": "application/json"},
        )
        assert r_deep.status_code == 422
        assert isinstance(r_deep.json().get("detail"), str) and r_deep.json()["detail"]

    # Positive check: valid JSON with >64 '{' inside string literal is NOT falsely rejected for nesting depth
    r_braces_str = client.post(
        "/api/yms/analyses/stream",
        content=flat_braces_in_str.encode("utf-8"),
        headers={"content-type": "application/json"},
    )
    assert r_braces_str.status_code == 422
    assert "nesting depth" not in r_braces_str.json()["detail"].lower()

    # 3. hub_fdc_revoke_case ambiguous timeout/5xx reconciliation protects write-ahead archive from accidental deletion
    remote_chunks: dict[str, dict] = {
        "case-r91-deleted-timeout": {
            "chunk_id": "case-r91-deleted-timeout",
            "title": "超时但上游已删案例",
            "subsystem": "vacuum_pressure",
            "text": "Vat Valve 卡滞导致腔室压漂。",
        },
        "case-r91-unknown-timeout": {
            "chunk_id": "case-r91-unknown-timeout",
            "title": "超时且核验不可达案例",
            "subsystem": "rf_match",
            "text": "RF 匹配器反射功率飙升。",
        },
        "case-r91-still-present": {
            "chunk_id": "case-r91-still-present",
            "title": "超时但上游仍在案例",
            "subsystem": "helium_chuck",
            "text": "He 背冷压力抖动。",
        },
        "case-r91-connect-err": {
            "chunk_id": "case-r91-connect-err",
            "title": "建连失败案例",
            "subsystem": "tcp_rf",
            "text": "TCP 功率波动。",
        },
        "case-r91-504-unknown": {
            "chunk_id": "case-r91-504-unknown",
            "title": "504 且核验失败案例",
            "subsystem": "optical_oes",
            "text": "OES 终点漂移。",
        },
    }
    delete_behavior = {"mode": "normal"}
    get_fail_after_delete = {"fail_next_get": False}

    class _FakeResp:
        def __init__(self, status_code: int, payload=None, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text
            self.headers = {"content-type": "application/json"}
            self.content = (
                json.dumps(payload, ensure_ascii=False).encode("utf-8")
                if payload is not None
                else text.encode("utf-8")
            )

        def json(self):
            return self._payload

    class _TimeoutReconcileFdcClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, **kwargs):
            if get_fail_after_delete["fail_next_get"]:
                get_fail_after_delete["fail_next_get"] = False
                raise httpx.ReadTimeout("reconcile probe timed out")
            return _FakeResp(200, list(remote_chunks.values()))

        async def delete(self, url: str, headers=None, **kwargs):
            cid = url.rsplit("/", 1)[-1]
            mode = delete_behavior["mode"]
            if mode == "delete_then_timeout":
                remote_chunks.pop(cid, None)
                raise httpx.ReadTimeout("upstream deleted then response timed out")
            if mode == "timeout_and_probe_timeout":
                remote_chunks.pop(cid, None)
                get_fail_after_delete["fail_next_get"] = True
                raise httpx.ReadTimeout("upstream timed out and stayed unreachable")
            if mode == "timeout_still_present":
                raise httpx.ReadTimeout("upstream timed out before deleting")
            if mode == "connect_error":
                raise httpx.ConnectError("connection refused")
            if mode == "504_and_probe_timeout":
                remote_chunks.pop(cid, None)
                get_fail_after_delete["fail_next_get"] = True
                return _FakeResp(504, text="gateway timeout")
            remote_chunks.pop(cid, None)
            return _FakeResp(200, {"deleted": cid})

        async def post(self, url: str, headers=None, json=None, **kwargs):
            if isinstance(json, dict) and json.get("chunk_id"):
                remote_chunks[json["chunk_id"]] = {
                    "chunk_id": json["chunk_id"],
                    "title": json.get("title", ""),
                    "subsystem": json.get("subsystem", "vacuum_pressure"),
                    "text": json.get("body", ""),
                }
            return _FakeResp(201, {"created": True})

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _TimeoutReconcileFdcClient)

    # Case A: DELETE timed out AFTER upstream deleted -> reconciliation detects absent -> succeeds & keeps archive -> restore works
    delete_behavior["mode"] = "delete_then_timeout"
    r_a = client.post("/api/hub/fdc/cases/case-r91-deleted-timeout/revoke", json={"reason": "超时核验测试"})
    assert r_a.status_code == 200
    assert r_a.json()["case"]["chunk_id"] == "case-r91-deleted-timeout"
    arch_a = sdb.get_archived_fdc_case("case-r91-deleted-timeout")
    assert arch_a is not None and arch_a["status"] == "revoked" and "Vat Valve" in arch_a["body"]
    # Write -> Read-Back closed loop: restore recovers the case cleanly
    assert client.post("/api/hub/fdc/cases/case-r91-deleted-timeout/restore").status_code == 200
    assert "case-r91-deleted-timeout" in remote_chunks
    assert sdb.get_archived_fdc_case("case-r91-deleted-timeout")["status"] == "active"

    # Case B: DELETE timed out AND reconcile probe also timed out -> 502 while PRESERVING write-ahead archive (zero data loss)
    delete_behavior["mode"] = "timeout_and_probe_timeout"
    r_b = client.post("/api/hub/fdc/cases/case-r91-unknown-timeout/revoke", json={"reason": "双重超时保归档"})
    assert r_b.status_code == 502
    assert "保留本地归档" in r_b.json()["detail"]
    arch_b = sdb.get_archived_fdc_case("case-r91-unknown-timeout")
    assert arch_b is not None and arch_b["status"] == "revoked" and "RF 匹配器" in arch_b["body"]
    # Recoverable via restore once upstream comes back
    assert client.post("/api/hub/fdc/cases/case-r91-unknown-timeout/restore").status_code == 200
    assert "case-r91-unknown-timeout" in remote_chunks

    # Case C: DELETE timed out BUT reconcile probe verifies chunk still exists upstream -> 502 & safely rolls back archive
    delete_behavior["mode"] = "timeout_still_present"
    r_c = client.post("/api/hub/fdc/cases/case-r91-still-present/revoke", json={"reason": "未删回滚"})
    assert r_c.status_code == 502
    assert sdb.get_archived_fdc_case("case-r91-still-present") is None
    assert "case-r91-still-present" in remote_chunks

    # Case D: ConnectError (never reached upstream) -> 502 & safely rolls back archive
    delete_behavior["mode"] = "connect_error"
    r_d = client.post("/api/hub/fdc/cases/case-r91-connect-err/revoke", json={"reason": "建连失败回滚"})
    assert r_d.status_code == 502
    assert sdb.get_archived_fdc_case("case-r91-connect-err") is None
    assert "case-r91-connect-err" in remote_chunks

    # Case E: HTTP 504 with unreachable reconcile probe -> 504 while PRESERVING write-ahead archive
    delete_behavior["mode"] = "504_and_probe_timeout"
    r_e = client.post("/api/hub/fdc/cases/case-r91-504-unknown/revoke", json={"reason": "504 保归档"})
    assert r_e.status_code == 504
    arch_e = sdb.get_archived_fdc_case("case-r91-504-unknown")
    assert arch_e is not None and arch_e["status"] == "revoked" and "OES" in arch_e["body"]


def test_round97_sql_subquery_correlated_join_fdc_restore_reconcile_csv_and_multimodal_content(
    tmp_path, monkeypatch
) -> None:
    """Round 97 (Perspective B): block unaliased-subquery & outer-correlated Cartesian JOIN bypasses,
    reconcile hub_fdc_restore_case ambiguous timeout/5xx/409 + suppress split-brain dual-presence,
    harden wafer CSV header/integer coordinate validation across Python & JS, and normalize multimodal LLM content."""
    from dataclasses import replace
    import shutil
    import subprocess

    from app.config import get_settings
    from app.utils import normalize_message_content
    from app.vision.features import parse_wafer_csv

    # 1. SQL Guard: block unaliased subquery JOIN ... ON and outer-correlated JOIN bypasses
    blocked_r97_sqls = [
        # Unaliased subquery joined with ON referencing two prior tables (leaves subquery completely unlinked)
        "SELECT a.wafer_id FROM v_wafer_summary a JOIN v_lot_routing b ON a.wafer_id = b.wafer_id JOIN (SELECT wafer_id FROM v_wafer_summary) ON a.wafer_id = b.wafer_id",
        "SELECT a.wafer_id FROM v_wafer_summary a JOIN (SELECT wafer_id FROM v_lot_routing) ON a.wafer_id = a.lot_id",
        # Correlated outer-alias JOIN bypass: inner b x c has no join predicate between b and c
        "SELECT a.wafer_id FROM v_wafer_summary a WHERE EXISTS (SELECT 1 FROM v_lot_routing b JOIN v_wat_metrics c ON c.wafer_id = a.wafer_id)",
        "SELECT a.wafer_id FROM v_wafer_summary a WHERE EXISTS (SELECT 1 FROM v_lot_routing b JOIN v_wat_metrics c ON a.wafer_id = c.wafer_id)",
        "SELECT a.wafer_id FROM v_wafer_summary a WHERE EXISTS (SELECT 1 FROM v_lot_routing b JOIN v_wat_metrics c ON c.wafer_id = a.wafer_id OR c.lot_id = a.lot_id)",
        "SELECT a.wafer_id FROM v_wafer_summary a WHERE EXISTS (SELECT 1 FROM v_lot_routing b JOIN v_wat_metrics c ON edge_cd_nm = a.yield_pct)",
    ]
    for bad_sql in blocked_r97_sqls:
        try:
            validate_and_rewrite_sql(bad_sql)
        except SqlGuardError:
            continue
        pytest.fail(f"Expected SqlGuardError for: {bad_sql}")

    # Positive real DuckDB execution for valid aliased subquery, correlated inner equi-join, and USING
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    benign_r97_sqls = [
        "SELECT a.wafer_id FROM v_wafer_summary a JOIN (SELECT wafer_id FROM v_lot_routing) s ON a.wafer_id = s.wafer_id LIMIT 5",
        "SELECT a.wafer_id FROM v_wafer_summary a WHERE EXISTS (SELECT 1 FROM v_lot_routing b JOIN v_wat_metrics c ON c.wafer_id = b.wafer_id AND c.lot_id = a.lot_id) LIMIT 5",
        "SELECT a.wafer_id FROM v_wafer_summary a JOIN (SELECT wafer_id FROM v_lot_routing) USING (wafer_id) LIMIT 5",
    ]
    for ok_sql in benign_r97_sqls:
        validated = validate_and_rewrite_sql(ok_sql, max_limit=10)
        assert validated.enforced_limit == 5
        exec_res = ddb.execute_readonly_sql(ok_sql, max_limit=10)
        assert isinstance(exec_res["rows"], list)

    # 2. FDC case restore ambiguous timeout/5xx/409 reconciliation & split-brain suppression
    db_path = tmp_path / "r97_fdc_restore.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(
        get_settings(),
        sqlite_path=db_path,
        fdc_base_url="http://fdc.invalid:8001",
        fdc_admin_api_key="fdc-secret-r97",
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vision_vlm_enabled=False,
        max_daily_llm_calls=50,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)

    for cid, title in (
        ("case-r97-timeout-present", "超时但上游已写"),
        ("case-r97-504-present", "504但上游已写"),
        ("case-r97-409-present", "409上游已存在"),
        ("case-r97-timeout-absent", "超时且未写入"),
        ("case-r97-timeout-unknown", "超时且核验不可达"),
        ("case-r97-504-unknown", "504且核验不可达"),
        ("case-r97-connect-err", "建连失败"),
        ("case-r97-sqlite-err", "本地同步失败"),
    ):
        sdb.archive_fdc_case(
            chunk_id=cid,
            title=title,
            subsystem="vacuum_pressure",
            body=f"body for {cid}",
            reason="测试归档",
        )

    remote_chunks: dict[str, dict] = {
        "case-r97-409-present": {
            "chunk_id": "case-r97-409-present",
            "title": "409上游已存在",
            "subsystem": "vacuum_pressure",
            "text": "already upstream",
        },
    }
    post_behavior = {"mode": "normal"}
    get_fail_next = {"fail": False}

    class _FakeResp:
        def __init__(self, status_code: int, payload=None, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text
            self.headers = {"content-type": "application/json"}
            self.content = (
                json.dumps(payload, ensure_ascii=False).encode("utf-8")
                if payload is not None
                else text.encode("utf-8")
            )

        def json(self):
            return self._payload

    class _RestoreReconcileClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, **kwargs):
            if get_fail_next["fail"]:
                get_fail_next["fail"] = False
                raise httpx.ReadTimeout("reconcile probe timed out")
            return _FakeResp(200, list(remote_chunks.values()))

        async def post(self, url: str, headers=None, json=None, **kwargs):
            mode = post_behavior["mode"]
            cid = str((json or {}).get("chunk_id") or "")
            if mode == "write_then_timeout":
                remote_chunks[cid] = {"chunk_id": cid, "title": json.get("title", ""), "subsystem": json.get("subsystem", ""), "text": json.get("body", "")}
                raise httpx.ReadTimeout("upstream created then response timed out")
            if mode == "write_then_504":
                remote_chunks[cid] = {"chunk_id": cid, "title": json.get("title", ""), "subsystem": json.get("subsystem", ""), "text": json.get("body", "")}
                return _FakeResp(504, text="gateway timeout")
            if mode == "conflict_409":
                return _FakeResp(409, text="already exists")
            if mode == "timeout_absent":
                raise httpx.ReadTimeout("timed out before write")
            if mode == "timeout_unknown":
                get_fail_next["fail"] = True
                raise httpx.ReadTimeout("timed out and probe unreachable")
            if mode == "504_unknown":
                get_fail_next["fail"] = True
                return _FakeResp(504, text="gateway timeout")
            if mode == "connect_error":
                raise httpx.ConnectError("connection refused")
            remote_chunks[cid] = {"chunk_id": cid, "title": json.get("title", ""), "subsystem": json.get("subsystem", ""), "text": json.get("body", "")}
            return _FakeResp(201, {"created": True})

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _RestoreReconcileClient)
    client = TestClient(app)

    # Case A: POST timed out AFTER upstream wrote -> reconciled to 200 + local marked active
    post_behavior["mode"] = "write_then_timeout"
    r_ta = client.post("/api/hub/fdc/cases/case-r97-timeout-present/restore")
    assert r_ta.status_code == 200
    assert r_ta.json() == {"restored": "case-r97-timeout-present", "status": "active", "reconciled": True}
    assert sdb.get_archived_fdc_case("case-r97-timeout-present")["status"] == "active"

    # Case B: HTTP 504 AFTER upstream wrote -> reconciled to 200 + local marked active
    post_behavior["mode"] = "write_then_504"
    r_tb = client.post("/api/hub/fdc/cases/case-r97-504-present/restore")
    assert r_tb.status_code == 200 and r_tb.json()["reconciled"] is True
    assert sdb.get_archived_fdc_case("case-r97-504-present")["status"] == "active"

    # Case C: HTTP 409 when chunk already exists upstream -> reconciled to 200 + local marked active
    post_behavior["mode"] = "conflict_409"
    r_tc = client.post("/api/hub/fdc/cases/case-r97-409-present/restore")
    assert r_tc.status_code == 200 and r_tc.json()["reconciled"] is True
    assert sdb.get_archived_fdc_case("case-r97-409-present")["status"] == "active"

    # Case D: POST timed out & probe confirms absent -> 502 and archive stays revoked
    post_behavior["mode"] = "timeout_absent"
    r_td = client.post("/api/hub/fdc/cases/case-r97-timeout-absent/restore")
    assert r_td.status_code == 502
    assert sdb.get_archived_fdc_case("case-r97-timeout-absent")["status"] == "revoked"

    # Case E: POST timed out / 504 & probe unreachable -> 502 / 504 preserving local archive
    post_behavior["mode"] = "timeout_unknown"
    r_te1 = client.post("/api/hub/fdc/cases/case-r97-timeout-unknown/restore")
    assert r_te1.status_code == 502 and "保留本地归档" in r_te1.json()["detail"]
    assert sdb.get_archived_fdc_case("case-r97-timeout-unknown")["status"] == "revoked"

    post_behavior["mode"] = "504_unknown"
    r_te2 = client.post("/api/hub/fdc/cases/case-r97-504-unknown/restore")
    assert r_te2.status_code == 504 and "保留本地归档" in r_te2.json()["detail"]
    assert sdb.get_archived_fdc_case("case-r97-504-unknown")["status"] == "revoked"

    # Case F: ConnectError -> 502 without touching archive
    post_behavior["mode"] = "connect_error"
    r_tf = client.post("/api/hub/fdc/cases/case-r97-connect-err/restore")
    assert r_tf.status_code == 502
    assert sdb.get_archived_fdc_case("case-r97-connect-err")["status"] == "revoked"

    # Case G: Local SQLite mark_fdc_case_restored failure after upstream 201 -> HTTP 500 (not 502),
    #         and subsequent retry against upstream 409 self-heals local archive to active
    post_behavior["mode"] = "normal"
    orig_mark = sdb.mark_fdc_case_restored
    monkeypatch.setattr(sdb, "mark_fdc_case_restored", lambda _cid: (_ for _ in ()).throw(RuntimeError("disk locked")))
    r_tg = client.post("/api/hub/fdc/cases/case-r97-sqlite-err/restore")
    assert r_tg.status_code == 500 and "本地归档状态同步失败" in r_tg.json()["detail"]
    monkeypatch.setattr(sdb, "mark_fdc_case_restored", orig_mark)
    post_behavior["mode"] = "conflict_409"
    r_tg_retry = client.post("/api/hub/fdc/cases/case-r97-sqlite-err/restore")
    assert r_tg_retry.status_code == 200 and r_tg_retry.json()["reconciled"] is True
    assert sdb.get_archived_fdc_case("case-r97-sqlite-err")["status"] == "active"

    # Write -> Read-Back closed loop via GET /api/hub/fdc/cases: reconciled cases are strictly active, never dual-listed
    cases_after = client.get("/api/hub/fdc/cases").json()
    active_after = {c["chunk_id"] for c in cases_after["active"]}
    revoked_after = {c["chunk_id"] for c in cases_after["revoked"]}
    assert {
        "case-r97-timeout-present",
        "case-r97-504-present",
        "case-r97-409-present",
        "case-r97-sqlite-err",
    }.issubset(active_after)
    assert active_after.isdisjoint(revoked_after)

    # 3. Wafer CSV strict coordinate header & integer coordinate validation (Python + API + Frontend JS parity)
    bad_csv_cases = [
        "index,step,rf_power\n0,1,25.3\n1,1,25.4\n",
        "idx,sec,temp\n0,1,42.5\n1,1,43.0\n",
        "color,val,score\n0,1,2\n1,1,2\n",
        "x,y,pressure\n0,0,12\n1,0,14\n",
        "x,y,status\n0.5,1.5,2\n1.5,1.5,1\n",
        "x,y,status\n1e30,1e30,2\n",
        "x,y,status\n0,0,2.5\n",
    ]
    for bad_csv in bad_csv_cases:
        with pytest.raises(ValueError):
            parse_wafer_csv(bad_csv)
        resp_bad_csv = client.post("/api/yms/analyses/stream", json={"csv_text": bad_csv})
        assert resp_bad_csv.status_code == 422

    good_csv_cases = [
        ("x,y,status\n0,0,1\n1,0,2\n0,1,pass\n1,1,fail\n", [[1, 2], [1, 2]]),
        ('"Die X","Die Y","Status"\n0,0,1\n1,0,2\n', [[1, 2]]),
        ("col,row,val\n0,0,1.0\n1,0,2.0\n", [[1, 2]]),
    ]
    for good_csv, expected_grid in good_csv_cases:
        parsed_grid = parse_wafer_csv(good_csv)
        assert parsed_grid.tolist() == expected_grid

    node_bin = shutil.which("node")
    if node_bin:
        wafer_csv_js = (BASE_DIR / "frontend" / "src" / "utils" / "waferCsv.js").as_uri()
        js_check = (
            f"import {{ parseWaferCsvLocal }} from '{wafer_csv_js}';"
            f"const bads = {json.dumps(bad_csv_cases)};"
            "for (const b of bads) { if (parseWaferCsvLocal(b) !== null) throw new Error('Expected null for: ' + b); }"
            f"const goods = {json.dumps(good_csv_cases)};"
            "for (const [csv, exp] of goods) {"
            "  const res = parseWaferCsvLocal(csv);"
            "  if (!res || JSON.stringify(res.waferMap) !== JSON.stringify(exp)) throw new Error('Mismatch for: ' + csv);"
            "}"
            "console.log('OK');"
        )
        proc = subprocess.run([node_bin, "--input-type=module", "-e", js_check], capture_output=True, text=True, check=True)
        assert "OK" in proc.stdout

    # 4. Multimodal list `message.content` normalization across utils, graph.py (initial + retry), and yms_followup
    assert normalize_message_content([{"type": "text", "text": "hello"}, "world", {"type": "image_url"}]) == "hello\nworld"
    assert normalize_message_content(None) == ""

    valid_report = {
        "defect_pattern": "Edge-Ring",
        "is_composite": False,
        "severity": "high",
        "executive_summary": "独立上传晶圆边缘环失效，多模态列表内容解析成功。",
        "root_cause_hypotheses": [],
        "cited_evidence_ids": ["ONNX-01"],
        "eight_d_draft": {
            "d2_problem": "边缘环异常。",
            "d3_containment": ["隔离上传晶圆待复核。"],
            "d4_root_cause": "疑似聚焦环磨损，需补充 MES 路由核查。",
            "d5_corrective_actions": ["核查刻蚀腔室聚焦环 RF 时长。"],
            "d6_verification": ["控片验证良率恢复 >= 96%。"],
        },
    }
    llm_turn = {"n": 0}

    async def _fake_multimodal_llm(messages, settings, with_tools=True, json_mode=False):
        llm_turn["n"] += 1
        if llm_turn["n"] == 1:
            # First turn returns an invalid report inside multimodal list content -> triggers reflection retry
            bad_rep = {**valid_report, "cited_evidence_ids": ["FAKE-99"]}
            return {
                "choices": [{"message": {"role": "assistant", "content": [{"type": "text", "text": json.dumps(bad_rep, ensure_ascii=False)}]}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
            }
        # Retry turn returns valid report inside multimodal list content
        return {
            "choices": [{"message": {"role": "assistant", "content": [{"type": "text", "text": json.dumps(valid_report, ensure_ascii=False)}]}}],
            "usage": {"prompt_tokens": 25, "completion_tokens": 20, "total_tokens": 45},
        }

    monkeypatch.setattr(graph_mod, "_call_deepseek_chat", _fake_multimodal_llm)
    wm = np.array([[2, 2, 2, 2], [2, 1, 1, 2], [2, 1, 1, 2], [2, 2, 2, 2]], dtype=np.uint8)

    async def _run_mm_stream():
        out = []
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=wm,
            wafer_id="R97-MM-WAFER",
            lot_id="CUSTOM_UPLOAD",
            force_deep=True,
            include_wafer_snapshot=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            out.append(ev)
        return out

    mm_evts = asyncio.run(_run_mm_stream())
    done_mm = next(e["data"] for e in mm_evts if e["event"] == "done")
    assert done_mm["report"]["generation_mode"].startswith("deepseek_verified:")
    mm_aid = done_mm["analysis_id"]
    read_mm = client.get(f"/api/yms/analyses/{mm_aid}")
    assert read_mm.status_code == 200
    assert read_mm.json()["report"]["executive_summary"] == valid_report["executive_summary"]

    # Follow-up endpoint with multimodal list content returns clean text (not Python list repr)
    class _FollowupListClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None, **kwargs):
            resp = _FakeResp(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": [
                                    {"type": "text", "text": "基于 ONNX-01 判定边缘环异常，建议优先核查聚焦环。"}
                                ]
                            }
                        }
                    ],
                    "usage": {"total_tokens": 30},
                },
            )
            resp.raise_for_status = lambda: None  # type: ignore[attr-defined]
            return resp

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FollowupListClient)
    fu_resp = client.post(f"/api/yms/analyses/{mm_aid}/followup", json={"question": "优先排查什么？"})
    assert fu_resp.status_code == 200
    fu_body = fu_resp.json()
    assert fu_body["fallback"] is False
    assert fu_body["answer"] == "基于 ONNX-01 判定边缘环异常，建议优先核查聚焦环。"













