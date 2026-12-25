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
