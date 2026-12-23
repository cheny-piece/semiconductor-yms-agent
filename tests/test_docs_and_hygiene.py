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
