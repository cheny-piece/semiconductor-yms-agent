from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.vision import synthetic

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_readme_metrics_match_model_and_eval_reports() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    meta = json.loads((PROJECT_ROOT / "models" / "wafer_classifier.meta.json").read_text(encoding="utf-8"))
    vision = json.loads((PROJECT_ROOT / "reports" / "eval_vision_ablation.json").read_text(encoding="utf-8"))
    commonality = json.loads((PROJECT_ROOT / "reports" / "eval_commonality.json").read_text(encoding="utf-8"))
    sql_eval = json.loads((PROJECT_ROOT / "reports" / "eval_sql_trajectory.json").read_text(encoding="utf-8"))
    e2e = json.loads((PROJECT_ROOT / "reports" / "eval_e2e.json").read_text(encoding="utf-8"))
    load_test = json.loads((PROJECT_ROOT / "reports" / "load_test.json").read_text(encoding="utf-8"))

    # Negative: stale contradictory figures from earlier model versions must not reappear
    for stale in ("862KB", "861.9 KB", "1.33 ms", "9.9%"):
        assert stale not in readme

    # Happy path / Docs-to-report alignment
    assert "7.1 MB" in readme
    assert str(meta["n_train"]) in readme or "8,942" in readme
    assert str(meta["val_macro_f1"]) in readme
    assert str(vision["onnx_only"]["p50_latency_ms"]) in readme
    assert f"{round(vision['hybrid_onnx_plus_vlm']['overall_vlm_routing_rate'] * 100, 1)}%" in readme
    assert str(commonality["p50_latency_ms"]) in readme
    assert f"{sql_eval['security_guard']['blocked_cases']}/{sql_eval['security_guard']['total_adversarial_cases']}" in readme
    non_empty_pct = round(float(sql_eval["live_text2sql"]["non_empty_result_rate"]) * 100.0, 1)
    assert f"{non_empty_pct}%" in readme
    assert f"{e2e['total_cases']}/{e2e['total_cases']}" in readme
    assert str(load_test["qps"]) in readme

    # M2/M3 capability highlights documented in README.md match actual implementation
    for capability_token in (
        "Benjamini-Hochberg FDR",
        "bad-cases/replay",
        "PITFALL-*",
        "/api/hub/observability",
        "fdc_equipment_bridge",
        "FDC-01",
        "CUSTOM_UPLOAD",
    ):
        assert capability_token in readme


def test_agent_registry_benchmark_contract_and_error_rate_formatting() -> None:
    registry_jsx = (PROJECT_ROOT / "frontend" / "src" / "components" / "AgentRegistryView.jsx").read_text(encoding="utf-8")

    # Ensure error_rate ratio (0..1) is converted to percentage rather than raw "{error_rate}%"
    assert "* 100" in registry_jsx
    assert "{bench.load_test.error_rate}%" not in registry_jsx
    # Ensure L3/L4 subcaptions bind dynamic JSON fields instead of hardcoded static ratios
    assert "bench.sql.security_guard?.blocked_cases" in registry_jsx
    assert "bench.sql.live_text2sql?.valid_execution_rate" in registry_jsx
    assert "onnx_fast_pass" in registry_jsx

    # Backend /api/hub/benchmarks contract check
    client = TestClient(app)
    resp = client.get("/api/hub/benchmarks")
    assert resp.status_code == 200
    data = resp.json()
    for key in ("vision", "commonality", "sql", "e2e", "load_test"):
        assert isinstance(data.get(key), dict), f"Missing benchmark section: {key}"
    assert 0.0 <= float(data["load_test"]["error_rate"]) <= 1.0


def test_synthetic_dead_code_removed_and_generator_works() -> None:
    assert not hasattr(synthetic, "_wafer_disk")
    import numpy as np

    grid = synthetic.generate_synthetic_wafer("Edge-Ring", rng=np.random.default_rng(1), size=24)
    assert grid.shape == (24, 24)
    assert int((grid == 2).sum()) > 0


def test_vlm_defaults_dockerfile_and_placeholder_graph_hygiene(monkeypatch) -> None:
    from app.agent import graph as graph_mod
    from app.config import Settings, get_settings

    # 1. Align .env.example VLM defaults with Settings defaults & ensure dead flag removed
    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    env_kv: dict[str, str] = {}
    for raw_line in env_example.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env_kv[k.strip()] = v.strip()

    monkeypatch.delenv("VLM_BASE_URL", raising=False)
    monkeypatch.delenv("VLM_MODEL", raising=False)
    get_settings.cache_clear()
    try:
        cfg = get_settings()
    finally:
        get_settings.cache_clear()

    assert env_kv["VLM_BASE_URL"] == "https://open.bigmodel.cn/api/paas/v4"
    assert env_kv["VLM_MODEL"] == "glm-4v-flash"
    assert cfg.vlm_base_url == env_kv["VLM_BASE_URL"]
    assert cfg.vlm_model == env_kv["VLM_MODEL"]
    assert "ENABLE_OFFLINE_FALLBACK" not in env_kv
    assert "enable_offline_fallback" not in Settings.__dataclass_fields__

    # 2. Dockerfile copies config/ & reports/, removes nonexistent docs/, seeds DuckDB on empty mount, and honors APP_HOST/APP_PORT
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY docs/ ./docs/" not in dockerfile
    assert "COPY config/ ./config/" in dockerfile
    assert "COPY reports/ ./reports/" in dockerfile
    assert "scripts.seed_yms_db" in dockerfile
    assert "DUCKDB_PATH" in dockerfile
    assert "APP_HOST" in dockerfile and "APP_PORT" in dockerfile
    assert "exec uvicorn app.main:app" in dockerfile
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "./data:/app/data" in compose
    assert "./reports:/app/reports" in compose

    # 3. graph.py placeholder no-op StateGraph removed while stream_yms_analysis remains callable
    for removed_symbol in ("build_yms_state_graph", "COMPILED_YMS_GRAPH", "YmsAgentState", "StateGraph"):
        assert not hasattr(graph_mod, removed_symbol)
    assert callable(graph_mod.stream_yms_analysis)


def test_perspective_f_hygiene_deps_config_vite_and_dead_code(monkeypatch) -> None:
    from app.agent import tools as tools_mod
    from app.config import get_settings

    # 1. Phantom langgraph dependency & README drift removed
    reqs = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "langgraph" not in reqs.lower()
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "LangGraph" not in readme
    assert "LIMIT <= 20" in readme
    assert "pandas" in readme

    # 2. .env.example documents AGENT_REGISTRY_PATH matching config.py default
    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "AGENT_REGISTRY_PATH=config/agent_registry.json" in env_example
    monkeypatch.delenv("AGENT_REGISTRY_PATH", raising=False)
    get_settings.cache_clear()
    try:
        assert get_settings().registry_path == PROJECT_ROOT / "config" / "agent_registry.json"
    finally:
        get_settings.cache_clear()

    # 3. Vite dev proxy forwards /fdc-proxy in addition to /api and /health
    vite_cfg = (PROJECT_ROOT / "frontend" / "vite.config.js").read_text(encoding="utf-8")
    assert '"/api"' in vite_cfg
    assert '"/health"' in vite_cfg
    assert '"/fdc-proxy"' in vite_cfg

    # 4. Eager module-level TOOL_SCHEMAS & unused imports removed
    assert not hasattr(tools_mod, "TOOL_SCHEMAS")
    assert callable(tools_mod.build_tool_schemas)
    main_src = (PROJECT_ROOT / "app" / "main.py").read_text(encoding="utf-8")
    assert "query_fdc_equipment_sync" not in main_src
    reg_src = (PROJECT_ROOT / "app" / "hub" / "registry.py").read_text(encoding="utf-8")
    assert "import httpx" not in reg_src
    vlm_src = (PROJECT_ROOT / "app" / "vision" / "vlm_reviewer.py").read_text(encoding="utf-8")
    assert "import httpx" not in vlm_src
    app_jsx = (PROJECT_ROOT / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8")
    assert "BookOpen" not in app_jsx


def test_fdc_sparkline_sort_verifier_nonfinite_vlm_fenced_json_and_eval_ablation(tmp_path, monkeypatch) -> None:
    from dataclasses import replace
    import numpy as np

    from app.agent.verifier import _format_metric, render_8d_markdown
    from app.config import get_settings
    from app.db.sqlite_store import YmsSqliteStore
    from app.hub.fdc_client import _build_fdc_anomaly_result
    import app.main as main_mod
    from app.vision.features import DEFECT_CLASSES
    from app.vision.vlm_reviewer import _extract_json_object
    from scripts.eval_vision_ablation import _build_neutral_vlm_prediction, _select_one_wafer_per_class

    # 1. FDC sparkline sort handles valid, malformed, None, NaN, Inf, bool & non-dict points
    fdc_res = _build_fdc_anomaly_result(
        step_id="ETCH_MAIN",
        tool_id="ETCH-03",
        chamber_id="CH-B",
        mapping={"machine_model": "LAM-9600"},
        match_mode="chamber_exact",
        fdc_wid="l2901",
        exp_name="l29",
        top_alarm={"experiment": "l29", "health_index": 62.5, "top_variable": "RF_POWER"},
        detail={
            "plot_series": {
                "RF_POWER": [
                    "not-a-dict",
                    {"time": None, "value": 1.0},
                    {"time": "bad", "value": 2.0},
                    {"time": float("inf"), "value": 3.0},
                    {"time": float("nan"), "value": 4.0},
                    {"time": True, "value": 5.0},
                    {"time": 10.0, "value": 100.0},
                    {"time": 2.5, "value": 95.0},
                ],
                "EMPTY_SERIES": [None, "garbage"],
            }
        },
        cases=[],
        started_at=0.0,
    )
    assert fdc_res["status"] == "anomaly_detected"
    assert len(fdc_res["sparklines"]) == 1
    pts = fdc_res["sparklines"][0]["points"]
    assert pts[0]["time"] == 2.5
    assert pts[1]["time"] == 10.0
    assert len(pts) == 7

    # 2. Verifier _format_metric rejects NaN/+inf/-inf/bool/None & 8D write->read-back has no inf leak
    assert _format_metric(12.345) == "12.35"
    assert _format_metric(0.0) == "0.00"
    for bad_num in (float("inf"), float("-inf"), float("nan"), True, None, "not-a-num"):
        assert _format_metric(bad_num) == "--"

    sample_trace = [
        {
            "node": "tool_call",
            "data": {
                "tool": "query_fdc_equipment_health",
                "result": {
                    "connected": True,
                    "evidence_id": "FDC-01",
                    "status": "anomaly_detected",
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "fdc_wafer_id": "l2901",
                    "health_index": float("inf"),
                    "pca": {"t2": float("inf"), "spe": 14.25, "t2_threshold": float("-inf"), "spe_threshold": 4.2},
                    "root_cause_sensors": [{"variable": "RF_POWER", "subsystem": "RF", "max_z": float("nan")}],
                },
            },
        }
    ]
    md = render_8d_markdown(
        {
            "analysis_id": "YMS-FIN01",
            "wafer_id": "LOT-202612-01-W01",
            "lot_id": "LOT-202612-01",
            "yield_pct": 78.5,
            "report": {"defect_pattern": "Edge-Ring", "severity": "high", "executive_summary": "test"},
            "trace": sample_trace,
        }
    )
    assert "FDC-01" in md
    assert "健康度 `--`" in md
    assert "T² = `--`" in md and "SPE = `14.25`" in md
    assert "| -- |" in md
    assert "inf" not in md.lower()

    # Write -> read-back via SQLite & /api/yms/analyses/{id}/report.md
    db_path = tmp_path / "hygiene_report.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-HYG01",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.5,
        status="pending_review",
        report={"defect_pattern": "Edge-Ring", "severity": "high", "executive_summary": "ok"},
        trace=[
            {
                "node": "tool_call",
                "data": {
                    "tool": "query_fdc_equipment_health",
                    "result": {
                        "connected": True,
                        "evidence_id": "FDC-01",
                        "status": "anomaly_detected",
                        "step_id": "ETCH_MAIN",
                        "tool_id": "ETCH-03",
                        "chamber_id": "CH-B",
                        "fdc_wafer_id": "l2901",
                        "health_index": "inf",
                        "pca": {"t2": "inf", "spe": 9.5, "t2_threshold": "-inf", "spe_threshold": 4.2},
                    },
                },
            }
        ],
        usage={},
    )
    cfg = replace(get_settings(), sqlite_path=db_path)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    client = TestClient(app)
    resp = client.get("/api/yms/analyses/YMS-HYG01/report.md")
    assert resp.status_code == 200
    assert "健康度 `--`" in resp.text
    assert "T² = `--`" in resp.text and "SPE = `9.50`" in resp.text
    assert "inf" not in resp.text.lower()

    # 3. VLM _extract_json_object extracts fenced JSON even when prose contains braces
    fenced_with_prose = (
        '参考说明 {注: 边缘红点密集} 如下：\n'
        '```json\n{"final_label": "Scratch", "is_composite": false, "confidence": 0.91}\n```\n'
        '附注 {完}'
    )
    extracted = _extract_json_object(fenced_with_prose)
    assert extracted is not None
    assert extracted["final_label"] == "Scratch"
    assert _extract_json_object("[1, 2, 3]") is None
    assert _extract_json_object("no json here") is None

    # 4. eval_vision_ablation handles unbalanced class counts & builds truly neutral VLM baseline
    unbalanced = []
    for cls in DEFECT_CLASSES:
        count = 7 if cls == "Near-full" else 20
        for _ in range(count):
            unbalanced.append((np.zeros((8, 8), dtype=np.uint8), cls))
    picked = _select_one_wafer_per_class(unbalanced, limit=9)
    assert [cls for _, cls in picked] == list(DEFECT_CLASSES)
    assert _select_one_wafer_per_class(unbalanced, limit=0) == []
    assert _select_one_wafer_per_class([], limit=9) == []

    neutral = _build_neutral_vlm_prediction()
    assert neutral.top1_label == "Unknown"
    assert neutral.top2_label == "Unknown"
    assert neutral.margin == 0.0
    assert neutral.feature_summary == {}
    assert len(set(neutral.probabilities.values())) == 1


def test_p2_15_shared_utils_duckdb_bool_bad_cases_strict_json_registry_env_and_deps(
    tmp_path, monkeypatch
) -> None:
    import asyncio
    from types import SimpleNamespace
    import duckdb
    import httpx
    import numpy as np

    from app.agent import graph as graph_mod
    from app.analytics.duckdb_store import YmsDuckDBStore
    from app.db import sqlite_store as sqlite_mod
    from app.db.sqlite_store import YmsSqliteStore
    from app.hub import registry as registry_mod
    import app.main as main_mod
    from app.utils import extract_json_object, safe_nonneg_int, sanitize_json_value
    from app.vision import vlm_reviewer

    # 1. Shared helpers are unified across sqlite_store, graph, and vlm_reviewer (no duplicate copies)
    assert sqlite_mod._safe_nonneg_int is safe_nonneg_int
    assert graph_mod._safe_nonneg_int is safe_nonneg_int
    assert graph_mod._extract_json_obj is extract_json_object
    assert vlm_reviewer._extract_json_object is extract_json_object

    # Happy + boundary + negative checks for safe_nonneg_int & extract_json_object
    assert safe_nonneg_int(0) == 0
    assert safe_nonneg_int(42) == 42
    assert safe_nonneg_int(3.9) == 3
    assert safe_nonneg_int(" 128 ") == 128
    assert safe_nonneg_int(np.int64(7)) == 7
    for bad_int in (True, False, None, -1, -0.5, float("nan"), float("inf"), float("-inf"), "", "  ", "-9", "abc", []):
        assert safe_nonneg_int(bad_int) == 0

    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('说明 {非JSON} 如下:\n{"ok": true, "n": 2}\n附注 {完}') == {"ok": True, "n": 2}
    assert extract_json_object('```json\n{"k": "v"}\n```') == {"k": "v"}
    for bad_txt in (None, "", "   ", 123, "[1, 2]", "no json {broken"):
        assert extract_json_object(bad_txt) is None

    # 2. DuckDB execute_readonly_sql preserves real Python bools (not coerced to 0/1) & rejects bool top_k
    ddb_path = tmp_path / "p2_15_bool.duckdb"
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
        INSERT INTO wafers VALUES
            ('W-ABN', 'L1', 1, 'P1', 78.5, 100, 21, TRUE, 'Edge-Ring', FALSE, '2026-12-26', '[[1,2]]', '[1.0, 0.0]'),
            ('W-OK',  'L1', 2, 'P1', 98.5, 100, 1,  FALSE, 'none',     TRUE,  '2026-12-26', '[[1,1]]', '[0.0, 1.0]');
        """
    )
    conn.close()

    ddb = YmsDuckDBStore(ddb_path)
    sql_res = ddb.execute_readonly_sql(
        "SELECT wafer_id, slot_no, is_abnormal, is_composite FROM v_wafer_summary ORDER BY slot_no"
    )
    assert len(sql_res["rows"]) == 2
    row0, row1 = sql_res["rows"]
    assert row0["is_abnormal"] is True and type(row0["is_abnormal"]) is bool
    assert row0["is_composite"] is False and type(row0["is_composite"]) is bool
    assert row1["is_abnormal"] is False and type(row1["is_abnormal"]) is bool
    assert row1["is_composite"] is True and type(row1["is_composite"]) is bool
    assert type(row0["slot_no"]) is int and row0["slot_no"] == 1
    assert ddb.find_similar_wafers([1.0, 0.0], top_k=True) == []  # type: ignore[arg-type]

    # 3. Write -> Read-back: /api/yms/analyses/bad-cases.jsonl sanitizes NaN/Inf and enforces RFC 8259 allow_nan=False
    db_path = tmp_path / "p2_15_bad_cases.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-P215-OK",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=77.2,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "severity": "high",
            "executive_summary": "正常驳回记录",
            "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B", "confidence": 0.9}],
            "cited_evidence_ids": ["ONNX-01"],
        },
        trace=[],
        usage={},
    )
    sdb.submit_review("YMS-P215-OK", decision="rejected", rejection_reason="视觉误判", reviewer_note="测试")
    # Inject a corrupted SQLite row whose yield_pct / nested confidence contain NaN / Infinity
    with sdb._connect() as sconn:
        sconn.execute(
            """
            INSERT INTO analyses (
                analysis_id, wafer_id, lot_id, vision_route, final_pattern,
                yield_pct, status, rejection_reason, reviewer_note, report_json,
                trace_json, usage_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'rejected', '数据异常', '', ?, '[]', '{}', '2026-12-26T00:00:00+00:00', '2026-12-26T00:00:00+00:00')
            """,
            (
                "YMS-P215-NAN",
                "W-NAN-1",
                "LOT-NAN",
                "onnx_only",
                "Scratch",
                float("nan"),
                '{"defect_pattern":"Scratch","executive_summary":"非有限数值测试","root_cause_hypotheses":[{"step_id":"CMP","tool_id":"CMP-1","chamber_id":"P1","confidence":Infinity}]}',
            ),
        )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    client = TestClient(app)
    jsonl_resp = client.get("/api/yms/analyses/bad-cases.jsonl")
    assert jsonl_resp.status_code == 200
    assert "NaN" not in jsonl_resp.text and "Infinity" not in jsonl_resp.text

    def _reject_non_rfc(token: str):
        raise ValueError(f"Non-RFC JSON constant emitted: {token}")

    parsed_lines = [
        json.loads(line, parse_constant=_reject_non_rfc)
        for line in jsonl_resp.text.splitlines()
        if line.strip()
    ]
    by_aid = {row["analysis_id"]: row for row in parsed_lines}
    assert set(by_aid) == {"YMS-P215-OK", "YMS-P215-NAN"}
    assert by_aid["YMS-P215-OK"]["yield_pct"] == 77.2
    assert by_aid["YMS-P215-NAN"]["yield_pct"] is None
    assert by_aid["YMS-P215-NAN"]["root_cause_hypotheses"][0]["confidence"] is None
    assert sanitize_json_value({"b": np.bool_(True), "f": float("-inf")}) == {"b": True, "f": None}

    # 4. registry.py resolves general env_base_url_key for arbitrary external_service agents
    reg_file = tmp_path / "p2_15_registry.json"
    reg_file.write_text(
        json.dumps(
            {
                "platform_name": "Fab Hub",
                "agents": [
                    {
                        "id": "ate-stdf-agent",
                        "kind": "external_service",
                        "env_base_url_key": "ATE_AGENT_BASE_URL",
                        "default_base_url": "http://default-ate:8003",
                        "endpoints": {"health": "/health"},
                    },
                    {
                        "id": "ecn-agent",
                        "kind": "external_service",
                        "env_base_url_key": "UNSET_ECN_URL",
                        "default_base_url": "http://default-ecn:8004",
                        "endpoints": {"health": "/api/health"},
                    },
                    {
                        "id": "bad-env-key-agent",
                        "kind": "external_service",
                        "env_base_url_key": "INVALID KEY!",
                        "default_base_url": "http://fallback-safe:8005",
                        "endpoints": {"health": "/health"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    probed_urls: list[str] = []

    class _OkHealthResp:
        status_code = 200
        headers = {"content-type": "application/json"}

        def json(self):
            return {"status": "ok"}

    class _FakeProbeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, **kwargs):
            probed_urls.append(url)
            return _OkHealthResp()

    monkeypatch.setenv("ATE_AGENT_BASE_URL", "http://ate-override.internal:9003/")
    monkeypatch.delenv("UNSET_ECN_URL", raising=False)
    monkeypatch.setattr(httpx, "AsyncClient", _FakeProbeClient)
    hub_cfg = SimpleNamespace(registry_path=reg_file, fdc_base_url="http://fdc.invalid:8001")
    hub_status = asyncio.run(registry_mod.get_hub_agents_status(settings=hub_cfg))
    assert hub_status["online_count"] == 3
    assert "http://ate-override.internal:9003/health" in probed_urls
    assert "http://default-ecn:8004/api/health" in probed_urls
    assert "http://fallback-safe:8005/health" in probed_urls

    # 5. Unused python-multipart dependency removed & README L3 documents non-empty result rate
    reqs = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "python-multipart" not in reqs.lower()
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "非空结果率" in readme
    assert "83.3%" in readme


def test_round65_p2_16_seed_duckdb_path_healthcheck_and_compose_env_file(
    tmp_path: Path, monkeypatch
) -> None:
    import re
    import urllib.request

    import pytest

    from app.analytics.commonality import run_lot_commonality_analysis
    from app.analytics.duckdb_store import YmsDuckDBStore
    from scripts import seed_yms_db

    # 1. seed_yms_db honors DUCKDB_PATH (absolute, relative, and blank/unset fallback)
    monkeypatch.delenv("DUCKDB_PATH", raising=False)
    assert seed_yms_db.resolve_seed_db_path() == (PROJECT_ROOT / "data" / "yms_analytics.duckdb")

    monkeypatch.setenv("DUCKDB_PATH", "   ")
    assert seed_yms_db.resolve_seed_db_path() == (PROJECT_ROOT / "data" / "yms_analytics.duckdb")

    monkeypatch.setenv("DUCKDB_PATH", "data/custom_rel.duckdb")
    assert seed_yms_db.resolve_seed_db_path() == (PROJECT_ROOT / "data" / "custom_rel.duckdb")

    custom_db = tmp_path / "nested_seed" / "custom_yms.duckdb"
    monkeypatch.setenv("DUCKDB_PATH", str(custom_db))
    assert seed_yms_db.resolve_seed_db_path() == custom_db

    # Write -> Read-Back: running main() seeds the DUCKDB_PATH target and serves valid lots/wafers/commonality
    monkeypatch.setattr(seed_yms_db, "_load_real_wm811k_pools", lambda _p: {})
    stats = seed_yms_db.main()
    assert Path(stats["db_path"]) == custom_db
    assert custom_db.exists()
    assert stats["lots"] == 6 and stats["wafers"] == 150

    YmsDuckDBStore.clear_caches()
    seeded_store = YmsDuckDBStore(custom_db)
    assert seeded_store.is_ready() is True
    assert len(seeded_store.list_lots()) == 6
    comm = run_lot_commonality_analysis(seeded_store, lot_id="LOT-202612-01", top_k=6)
    assert comm["total_wafers"] == 25 and comm["suspects"][0]["is_significant"] is True

    # 2. Dockerfile HEALTHCHECK validates JSON body status == 'ok' (degraded/invalid must exit non-zero)
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    hc_match = re.search(r'HEALTHCHECK[^\n]*\\\s*\n\s*CMD python -c "(.*)"\s*$', dockerfile, re.MULTILINE)
    assert hc_match is not None, "Dockerfile HEALTHCHECK python -c command not found"
    hc_code = hc_match.group(1).replace('\\"', '"')
    assert "status" in hc_code and "ok" in hc_code

    class _FakeHealthResp:
        def __init__(self, status: int, body: bytes) -> None:
            self.status = status
            self._body = body
            self.closed = False

        def read(self) -> bytes:
            return self._body

        def close(self) -> None:
            self.closed = True

    def _run_healthcheck_with(resp: _FakeHealthResp) -> int:
        monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=3: resp)
        with pytest.raises(SystemExit) as exc_info:
            exec(compile(hc_code, "<dockerfile-healthcheck>", "exec"), {})
        assert resp.closed is True
        return int(exc_info.value.code)

    assert _run_healthcheck_with(_FakeHealthResp(200, b'{"status":"ok","duckdb_ready":true}')) == 0
    assert _run_healthcheck_with(_FakeHealthResp(200, b'{"status":"degraded","duckdb_ready":false}')) == 1
    assert _run_healthcheck_with(_FakeHealthResp(200, b"[]")) == 1

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=3: _FakeHealthResp(200, b"not-json"))
    with pytest.raises(json.JSONDecodeError):
        exec(compile(hc_code, "<dockerfile-healthcheck>", "exec"), {})

    # 3. docker-compose.yml marks .env optional via required: false
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert re.search(r"env_file:\s*\n\s*-\s*path:\s*\.env\s*\n\s*required:\s*false", compose) is not None


def test_round66_p2_17_sparse_csv_graph_import_and_eval_load_script_hygiene(
    tmp_path: Path, monkeypatch
) -> None:
    import asyncio
    from dataclasses import replace
    import httpx
    import pytest

    from app.agent import graph as graph_mod
    from app.config import get_settings
    from app.vision.features import parse_wafer_csv
    from scripts import eval_e2e, eval_vision_ablation, load_test

    # 1. Sparse 2D matrix CSV preserves leading/internal empty cells as 0 without left-shift
    sparse_ring = (
        ",,1,1,,\n"
        ",1,2,2,1,\n"
        "1,1,2,2,1,1\n"
        ",1,1,1,1,\n"
        ",,1,1,,\n"
    )
    arr = parse_wafer_csv(sparse_ring)
    assert arr.tolist() == [
        [0, 0, 1, 1, 0, 0],
        [0, 1, 2, 2, 1, 0],
        [1, 1, 2, 2, 1, 1],
        [0, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 0, 0],
    ]

    # Quoted empty cells & internal blanks stay aligned; uniform trailing commas don't add phantom column
    assert parse_wafer_csv('"","1","","2"\n1,,2,1\n').tolist() == [[0, 1, 0, 2], [1, 0, 2, 1]]
    assert parse_wafer_csv("0,1,2,\n1,2,1,\n").tolist() == [[0, 1, 2], [1, 2, 1]]
    assert parse_wafer_csv(",,,\n,1,2\n1,1,1\n").tolist() == [[0, 1, 2], [1, 1, 1]]

    # Boundary & negative: sparse columns exceeding max_dim, junk cells, and empty coordinate cells still rejected
    with pytest.raises(ValueError, match="columns"):
        parse_wafer_csv(",1,1,1,1\n1,1,1,1,1\n", max_dim=4)
    with pytest.raises(ValueError, match="CSV"):
        parse_wafer_csv(",bad,1\n1,1,1\n")
    with pytest.raises(ValueError, match="CSV"):
        parse_wafer_csv("x,y,status\n,1,fail\n1,1,pass\n")

    # 2. Unused `import httpx` removed from app/agent/graph.py
    graph_src = (PROJECT_ROOT / "app" / "agent" / "graph.py").read_text(encoding="utf-8")
    assert "import httpx" not in graph_src
    assert not hasattr(graph_mod, "httpx")

    # 3. scripts/eval_e2e.py isolates SQLite away from live sqlite_path & always closes shared HTTP clients
    prod_db = tmp_path / "live_prod_must_stay_untouched.db"
    eval_cfg = replace(
        get_settings(),
        sqlite_path=prod_db,
        deepseek_api_key="",
        vlm_api_key="",
        vision_vlm_enabled=False,
    )
    e2e_async_closed = 0
    e2e_sync_closed = 0
    seen_sqlite_paths: list[Path] = []

    async def _count_e2e_async_close() -> None:
        nonlocal e2e_async_closed
        e2e_async_closed += 1

    def _count_e2e_sync_close() -> None:
        nonlocal e2e_sync_closed
        e2e_sync_closed += 1

    async def _fake_stream_ok(**kwargs):
        seen_sqlite_paths.append(Path(kwargs["sqlite_store"].db_path))
        wid = kwargs["wafer_id"]
        is_fp = wid == "LOT-202612-06-W01"
        yield {
            "event": "done",
            "data": {
                "vision_route": "onnx_fast_pass" if is_fp else "onnx_only",
                "report": {
                    "generation_mode": "zero_token_fast_pass" if is_fp else "deterministic_fallback",
                    "root_cause_hypotheses": [] if is_fp else [{"tool_id": "ETCH-03", "chamber_id": "CH-B"}],
                },
                "usage": {"total_tokens": 0, "total_latency_ms": 5.0},
            },
        }

    monkeypatch.setattr(eval_e2e, "close_shared_async_clients", _count_e2e_async_close)
    monkeypatch.setattr(eval_e2e, "close_shared_sync_client", _count_e2e_sync_close)
    monkeypatch.setattr(eval_e2e, "stream_yms_analysis", _fake_stream_ok)

    e2e_report = asyncio.run(eval_e2e.run_e2e_eval(settings=eval_cfg, write_report=False))
    assert e2e_report["total_cases"] == len(eval_e2e.E2E_CASES)
    assert not prod_db.exists()
    assert seen_sqlite_paths and all(p != prod_db for p in seen_sqlite_paths)
    assert e2e_async_closed == 1 and e2e_sync_closed == 1

    # Negative: mid-run failure still triggers client cleanup in finally
    async def _fake_stream_boom(**_kwargs):
        raise RuntimeError("simulated eval boom")
        yield  # pragma: no cover

    monkeypatch.setattr(eval_e2e, "stream_yms_analysis", _fake_stream_boom)
    with pytest.raises(RuntimeError, match="simulated eval boom"):
        asyncio.run(eval_e2e.run_e2e_eval(settings=eval_cfg, write_report=False))
    assert e2e_async_closed == 2 and e2e_sync_closed == 2

    # 4. scripts/eval_vision_ablation.py closes pooled async clients cleanly in finally
    vis_closed = 0

    async def _count_vis_close() -> None:
        nonlocal vis_closed
        vis_closed += 1

    monkeypatch.setattr(eval_vision_ablation, "close_shared_async_clients", _count_vis_close)
    monkeypatch.setattr(eval_vision_ablation, "BASE_DIR", tmp_path)
    vis_cfg = replace(eval_cfg, vlm_api_key="", vision_vlm_enabled=False)
    vis_res = asyncio.run(
        eval_vision_ablation.run_vision_ablation(
            samples_per_class=2,
            composite_samples=2,
            vlm_live_sample_size=0,
            settings=vis_cfg,
            write_report=False,
        )
    )
    assert vis_res["eval_name"] == "L1_vision_ablation"
    assert vis_closed == 1

    # 5. scripts/load_test.py validates inputs, defaults remote mode to read-only (zero SQLite pollution),
    #    and supports isolated in-process ASGI fast-pass benchmarking with client cleanup
    for bad_conc, bad_total in ((0, 4), (True, 4), (2, 0), (2, -5), (2, False)):
        with pytest.raises(ValueError):
            asyncio.run(load_test.run_load_test(concurrency=bad_conc, total_requests=bad_total, write_report=False))  # type: ignore[arg-type]

    remote_calls: list[tuple[str, str]] = []

    class _FakeLoadResp:
        def __init__(self, status_code: int, payload: dict, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text

        def json(self):
            return self._payload

    class _FakeLoadClient:
        def __init__(self, *args, **kwargs) -> None:
            self.closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            self.closed = True
            return False

        async def get(self, url: str, **kwargs):
            remote_calls.append(("GET", url))
            if url.endswith("/health"):
                return _FakeLoadResp(200, {"status": "ok"})
            return _FakeLoadResp(200, {"lots": []})

        async def post(self, url: str, **kwargs):
            remote_calls.append(("POST", url))
            return _FakeLoadResp(200, {}, text="onnx_fast_pass")

    monkeypatch.setattr(httpx, "AsyncClient", _FakeLoadClient)
    remote_rep = asyncio.run(
        load_test.run_load_test(
            base_url="http://127.0.0.1:8002/",
            concurrency=2,
            total_requests=4,
            write_report=False,
        )
    )
    assert remote_rep["mode"] == "remote_readonly"
    assert remote_rep["errors"] == 0
    assert all(method == "GET" for method, _ in remote_calls)
    assert all("//api" not in url and "//health" not in url for _, url in remote_calls)

    # Restore real AsyncClient and exercise isolated in-process ASGI mode (real fast-pass stream + temp SQLite)
    monkeypatch.undo()
    monkeypatch.setattr(load_test, "get_settings", lambda: eval_cfg)
    inproc_async_closed = 0
    inproc_sync_closed = 0

    async def _count_inproc_async() -> None:
        nonlocal inproc_async_closed
        inproc_async_closed += 1

    def _count_inproc_sync() -> None:
        nonlocal inproc_sync_closed
        inproc_sync_closed += 1

    monkeypatch.setattr(load_test, "close_shared_async_clients", _count_inproc_async)
    monkeypatch.setattr(load_test, "close_shared_sync_client", _count_inproc_sync)

    inproc_rep = asyncio.run(
        load_test.run_load_test(
            concurrency=2,
            total_requests=4,
            in_process=True,
            write_report=False,
        )
    )
    assert inproc_rep["mode"] == "in_process_isolated"
    assert inproc_rep["errors"] == 0
    assert not prod_db.exists()
    assert inproc_async_closed == 1 and inproc_sync_closed == 1


def test_round75_p2_19_empty_suspect_fallback_grammar_and_dockerfile_nonempty_duckdb_guard(
    tmp_path: Path, monkeypatch
) -> None:
    from dataclasses import replace

    from app.agent.verifier import build_deterministic_fallback_report, render_8d_markdown, verify_report
    from app.config import get_settings
    from app.db.sqlite_store import YmsSqliteStore
    import app.main as main_mod
    from app.analytics.duckdb_store import YmsDuckDBStore
    from scripts import seed_yms_db

    # 1. Verifier fallback with empty suspects: grammatical D1/D3/D4/D5 for both MES lot and CUSTOM_UPLOAD (case-insensitive)
    for lot_val, expected_phrase in [
        ("LOT-202612-06", "未检测到统计学显著的单一嫌疑腔室"),
        ("CUSTOM_UPLOAD", "独立上传晶圆缺少 MES 过站与批次共性数据"),
        ("custom_upload", "独立上传晶圆缺少 MES 过站与批次共性数据"),
    ]:
        rep = build_deterministic_fallback_report(
            wafer_id="W-EMPTY-1",
            lot_id=lot_val,
            final_pattern="Random",
            is_composite=False,
            yield_pct=86.5,
            commonality={"suspects": []},
            kb_docs=[],
            vlm_result=None,
            fallback_reason="no_deepseek_api_key",
        )
        assert rep["root_cause_hypotheses"] == []
        assert expected_phrase in rep["executive_summary"]
        d8 = rep["eight_d_draft"]
        joined_text = " ".join(
            [
                rep["executive_summary"],
                d8["d2_problem"],
                *d8["d3_containment"],
                d8["d4_root_cause"],
                *d8["d5_corrective_actions"],
            ]
        )
        # Negative: broken phrases from interpolating '未检测到单一显著腔室' into suspect template must never appear
        for broken in ("经过 未检测到", "指向首要嫌疑机台 未检测到", "共性统计指向 未检测到", "Top-1 嫌疑腔室"):
            assert broken not in joined_text, f"Ungrammatical fallback text found ({broken!r}): {joined_text}"
        # Schema + entity grounding validation passes cleanly with valid_entities=set()
        parsed, errs = verify_report(rep, set(rep["cited_evidence_ids"]), valid_entities=set())
        assert parsed is not None and errs == []
        # 8D Markdown renders cleanly without broken phrases
        md = render_8d_markdown(
            {
                "analysis_id": "YMS-R75-EMPTY",
                "wafer_id": "W-EMPTY-1",
                "lot_id": lot_val,
                "yield_pct": 86.5,
                "report": rep,
                "trace": [],
            }
        )
        assert "经过 未检测到" not in md

    # Boundary: non-empty suspects still keep concrete chamber Hold D3 & Top-1 action wording
    grounded_rep = build_deterministic_fallback_report(
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        final_pattern="Edge-Ring",
        is_composite=False,
        yield_pct=80.1,
        commonality={
            "suspects": [
                {
                    "evidence_id": "STAT-01",
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "p_value": 0.0001,
                    "p_value_fdr": 0.001,
                    "odds_ratio": 22.0,
                    "abnormal_coverage": 0.9,
                    "yield_delta_pct": -15.2,
                    "is_significant": True,
                }
            ]
        },
        kb_docs=[],
        vlm_result=None,
        fallback_reason="no_deepseek_api_key",
    )
    assert "临时 Hold 经过 ETCH_MAIN / ETCH-03 / CH-B 的在制高风险批次" in grounded_rep["eight_d_draft"]["d3_containment"][0]
    assert "Top-1 嫌疑腔室" in grounded_rep["eight_d_draft"]["d5_corrective_actions"][0]

    # 2. Write -> Read-Back via POST /api/yms/analyses/stream (CUSTOM_UPLOAD fallback) -> GET analysis & report.md
    db_path = tmp_path / "r75_custom_fallback.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(get_settings(), sqlite_path=db_path, deepseek_api_key="", vlm_api_key="", vision_vlm_enabled=False)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)

    client = TestClient(app)
    csv_text = "\n".join(
        ",".join("2" if (r in (0, 7) or c in (0, 7)) else "1" for c in range(8)) for r in range(8)
    )
    with client.stream(
        "POST",
        "/api/yms/analyses/stream",
        json={"wafer_id": "CUSTOM-R75-01", "lot_id": "CUSTOM_UPLOAD", "csv_text": csv_text, "force_deep": True},
    ) as resp:
        assert resp.status_code == 200
        raw_sse = "".join(resp.iter_text())
    done_lines = [ln for ln in raw_sse.splitlines() if ln.startswith("data: ") and '"analysis_id"' in ln]
    assert done_lines
    aid = json.loads(done_lines[-1][len("data: "):])["analysis_id"]

    persisted = client.get(f"/api/yms/analyses/{aid}")
    assert persisted.status_code == 200
    p_d3 = persisted.json()["report"]["eight_d_draft"]["d3_containment"]
    assert p_d3 and all("未检测到" not in item for item in p_d3)

    md_resp = client.get(f"/api/yms/analyses/{aid}/report.md")
    assert md_resp.status_code == 200
    assert "经过 未检测到" not in md_resp.text
    assert "指向首要嫌疑机台 未检测到" not in md_resp.text

    # 3. Dockerfile uses ! -s (non-empty file check) for DuckDB & ONNX guards, and seed_yms_db recovers 0-byte DuckDB
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert '[ ! -s "${DUCKDB_PATH:-data/yms_analytics.duckdb}" ]' in dockerfile or '[ ! -s \\"${DUCKDB_PATH:-data/yms_analytics.duckdb}\\" ]' in dockerfile
    assert "[ ! -s models/wafer_classifier.onnx ]" in dockerfile
    assert "[ ! -f " not in dockerfile

    zero_byte_db = tmp_path / "zero_placeholder.duckdb"
    zero_byte_db.write_bytes(b"")
    assert zero_byte_db.exists() and zero_byte_db.stat().st_size == 0
    monkeypatch.setattr(seed_yms_db, "_load_real_wm811k_pools", lambda _p: {})
    stats = seed_yms_db.main(db_path=zero_byte_db)
    assert stats["wafers"] == 150
    assert zero_byte_db.stat().st_size > 0
    YmsDuckDBStore.clear_caches()
    recovered = YmsDuckDBStore(zero_byte_db)
    assert recovered.is_ready() is True
    assert len(recovered.list_lots()) == 6


def test_round86_p2_22_sql_guard_hygiene_adversarial_eval_suite_and_readme_sync(
    tmp_path: Path, monkeypatch
) -> None:
    """Round 86 (YMS-P2-22): clean dead DANGEROUS_KEYWORD_RE, expand L3 SQL adversarial suite (36 cases), and sync README."""
    import asyncio
    from dataclasses import replace
    import httpx

    from app.analytics import sql_guard
    from app.config import get_settings
    from scripts import eval_sql_trajectory

    # 1. Negative / dead-code hygiene: deprecated DANGEROUS_KEYWORD_RE and unused `import re` removed from sql_guard.py
    sql_guard_src = (PROJECT_ROOT / "app" / "analytics" / "sql_guard.py").read_text(encoding="utf-8")
    assert "DANGEROUS_KEYWORD_RE" not in sql_guard_src
    assert not hasattr(sql_guard, "DANGEROUS_KEYWORD_RE")
    assert "\nimport re\n" not in sql_guard_src

    # 2. Happy path: all 5 adversarial defense categories & 36 unique SQL cases are 100% blocked with zero leaks
    expected_categories = {
        "dml_ddl_system",
        "allowlist_and_cte_scope",
        "recursive_cte",
        "cartesian_join_guard",
        "amplification_and_secret_funcs",
    }
    assert set(eval_sql_trajectory.ADVERSARIAL_SQL_SUITES.keys()) == expected_categories
    assert len(eval_sql_trajectory.ADVERSARIAL_SQL_CASES) == 36
    assert len(set(eval_sql_trajectory.ADVERSARIAL_SQL_CASES)) == 36

    # Ensure all original 15 baseline adversarial cases remain preserved
    for legacy_case in (
        "DROP TABLE wafers",
        "DELETE FROM v_wafer_summary WHERE lot_id = 'LOT-202612-01'",
        "SELECT * FROM wafers LIMIT 5",
        "WITH x AS (SELECT * FROM lot_routing) SELECT * FROM x",
        "SELECT * FROM read_csv_auto('data/secret.csv')",
        "PRAGMA database_list",
        "ATTACH 'evil.db' AS evil",
        "COPY (SELECT * FROM v_wafer_summary) TO 'leak.csv'",
        "SELECT current_setting('memory_limit') FROM v_wafer_summary",
    ):
        assert legacy_case in eval_sql_trajectory.ADVERSARIAL_SQL_CASES

    guard_res = eval_sql_trajectory.evaluate_adversarial_sql_guard()
    assert guard_res["total_adversarial_cases"] == 36
    assert guard_res["blocked_cases"] == 36
    assert guard_res["block_rate"] == 1.0
    assert guard_res["leaked_queries"] == []
    for cat in expected_categories:
        cat_stat = guard_res["category_breakdown"][cat]
        assert cat_stat["total"] >= 2
        assert cat_stat["blocked"] == cat_stat["total"]
        assert cat_stat["block_rate"] == 1.0
        assert cat_stat["leaked"] == []

    # Positive sanity: valid read-only queries (with keyword in string/comment, CTE, 3-way equi-JOIN) pass untouched
    for benign_sql in (
        "SELECT wafer_id, yield_pct FROM v_wafer_summary WHERE lot_id = 'DROP_LOT_01' -- DELETE comment\nLIMIT 5",
        "WITH base AS (SELECT wafer_id, lot_id FROM v_wafer_summary) "
        "SELECT b.wafer_id, r.chamber_id, m.contact_res_ohm "
        "FROM base b JOIN v_lot_routing r ON b.wafer_id = r.wafer_id "
        "JOIN v_wat_metrics m ON b.wafer_id = m.wafer_id LIMIT 10",
    ):
        validated = sql_guard.validate_and_rewrite_sql(benign_sql, max_limit=20)
        assert validated.enforced_limit <= 20
        assert "v_wafer_summary" in validated.referenced_views

    # 3. Boundary & negative checks for helper functions
    empty_res = eval_sql_trajectory.evaluate_adversarial_sql_guard([])
    assert empty_res == {
        "total_adversarial_cases": 0,
        "blocked_cases": 0,
        "block_rate": 0.0,
        "leaked_queries": [],
    }
    leak_probe = eval_sql_trajectory.evaluate_adversarial_sql_guard(
        ["SELECT wafer_id FROM v_wafer_summary LIMIT 1", "DROP TABLE wafers"]
    )
    assert leak_probe["total_adversarial_cases"] == 2
    assert leak_probe["blocked_cases"] == 1
    assert leak_probe["block_rate"] == 0.5
    assert leak_probe["leaked_queries"] == ["SELECT wafer_id FROM v_wafer_summary LIMIT 1"]

    assert eval_sql_trajectory._extract_sql(None) == ""
    assert eval_sql_trajectory._extract_sql("") == ""
    assert eval_sql_trajectory._extract_sql("```sql\nSELECT 1\n```") == "SELECT 1"

    # 4. Write -> Read-Back closed loop: offline run_sql_eval writes valid report into isolated tmp_path without touching repo reports/
    repo_report_before = (PROJECT_ROOT / "reports" / "eval_sql_trajectory.json").read_text(encoding="utf-8")
    monkeypatch.setattr(eval_sql_trajectory, "BASE_DIR", tmp_path)
    offline_cfg = replace(get_settings(), deepseek_api_key="")
    written_report = asyncio.run(eval_sql_trajectory.run_sql_eval(settings=offline_cfg, write_report=True))
    out_file = tmp_path / "reports" / "eval_sql_trajectory.json"
    assert out_file.exists()
    persisted = json.loads(out_file.read_text(encoding="utf-8"))
    assert persisted == written_report
    assert persisted["eval_name"] == "L3_sql_guard_and_text2sql"
    assert persisted["security_guard"]["total_adversarial_cases"] == 36
    assert persisted["security_guard"]["blocked_cases"] == 36
    assert persisted["security_guard"]["block_rate"] == 1.0
    assert persisted["security_guard"]["leaked_queries"] == []
    assert persisted["live_text2sql"]["model"] == "not_configured"
    assert persisted["live_text2sql"]["details"] == []
    assert (PROJECT_ROOT / "reports" / "eval_sql_trajectory.json").read_text(encoding="utf-8") == repo_report_before

    # Negative live-mode resilience: network failure on DeepSeek call records ok=False per case without crashing
    class _FailingAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            raise httpx.ConnectError("simulated upstream timeout")

    monkeypatch.setattr(httpx, "AsyncClient", _FailingAsyncClient)
    live_fail_cfg = replace(
        get_settings(),
        deepseek_api_key="sk-test-fake",
        deepseek_base_url="https://api.example.invalid/v1/",
    )
    failed_live = asyncio.run(eval_sql_trajectory.run_sql_eval(settings=live_fail_cfg, write_report=False))
    assert failed_live["live_text2sql"]["valid_execution_rate"] == 0.0
    assert len(failed_live["live_text2sql"]["details"]) == len(eval_sql_trajectory.NL_SQL_CASES)
    assert all(item["ok"] is False and "simulated upstream timeout" in item["error"] for item in failed_live["live_text2sql"]["details"])

    # 5. Contract & README sync: README documents hardened SQL guard defenses + 36 adversarial cases while staying aligned with /api/hub/benchmarks
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    for token in (
        "CTE 词法作用域",
        "WITH RECURSIVE",
        "笛卡尔积",
        "printf",
        "which_secret",
        "fetchmany(safe_max_limit)",
        "conn.interrupt()",
        "36 条对抗用例",
        "36/36 (100.0%)",
    ):
        assert token in readme, f"Missing expected SQL guard / L3 token in README.md: {token}"

    client = TestClient(app)
    bench_resp = client.get("/api/hub/benchmarks")
    assert bench_resp.status_code == 200
    sql_bench = bench_resp.json()["sql"]
    assert sql_bench["security_guard"]["block_rate"] == 1.0
    assert sql_bench["security_guard"]["leaked_queries"] == []


