from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from fastapi.testclient import TestClient

import app.main as main_mod
from app.config import BASE_DIR
from app.db.sqlite_store import YmsSqliteStore
from app.main import app


def test_observability_summary_happy_path_and_aggregations(tmp_path: Path) -> None:
    db_path = tmp_path / "obs_happy.db"
    store = YmsSqliteStore(db_path)

    # Seed 4 analyses across routes and review statuses
    store.save_analysis(
        analysis_id="YMS-OBS-01",
        wafer_id="LOT-01-W01",
        lot_id="LOT-01",
        vision_route="onnx_fast_pass",
        final_pattern="none",
        yield_pct=98.2,
        status="fast_pass",
        report={"defect_pattern": "none"},
        trace=[],
        usage={
            "llm_calls": 0,
            "vlm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "total_latency_ms": 12.4,
            "estimated_cost_cny": 0.0,
        },
    )
    store.save_analysis(
        analysis_id="YMS-OBS-02",
        wafer_id="LOT-02-W01",
        lot_id="LOT-02",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.5,
        status="pending_review",
        report={"defect_pattern": "Edge-Ring", "executive_summary": "s", "root_cause_hypotheses": [], "eight_d_draft": {}},
        trace=[],
        usage={
            "llm_calls": 2,
            "vlm_calls": 0,
            "prompt_tokens": 1000,
            "completion_tokens": 300,
            "total_tokens": 1300,
            "total_latency_ms": 1800.0,
            "estimated_cost_cny": 0.0044,
        },
    )
    store.save_analysis(
        analysis_id="YMS-OBS-03",
        wafer_id="LOT-03-W01",
        lot_id="LOT-03",
        vision_route="vlm_reviewed",
        final_pattern="Edge-Ring+Scratch",
        yield_pct=72.0,
        status="pending_review",
        report={"defect_pattern": "Edge-Ring+Scratch", "executive_summary": "s", "root_cause_hypotheses": [], "eight_d_draft": {}},
        trace=[],
        usage={
            "llm_calls": 3,
            "vlm_calls": 1,
            "prompt_tokens": 1500,
            "completion_tokens": 500,
            "total_tokens": 2000,
            "total_latency_ms": 3200.0,
            "estimated_cost_cny": 0.0070,
        },
    )
    store.save_analysis(
        analysis_id="YMS-OBS-04",
        wafer_id="LOT-04-W01",
        lot_id="LOT-04",
        vision_route="text_fallback",
        final_pattern="Center",
        yield_pct=81.0,
        status="pending_review",
        report={"defect_pattern": "Center", "executive_summary": "s", "root_cause_hypotheses": [], "eight_d_draft": {}},
        trace=[],
        usage={
            "llm_calls": 1,
            "vlm_calls": 0,
            "prompt_tokens": 500,
            "completion_tokens": 200,
            "total_tokens": 700,
            "total_latency_ms": 950.0,
            "estimated_cost_cny": 0.0026,
        },
    )
    store.submit_review("YMS-OBS-02", "confirmed")
    store.submit_review("YMS-OBS-03", "rejected", rejection_reason="根因定位偏差")

    assert store.check_and_increment_usage("llm", max_limit=50, tokens=1300) is True
    assert store.check_and_increment_usage("llm", max_limit=50, tokens=2000) is True
    assert store.check_and_increment_usage("vlm", max_limit=20, tokens=0) is True

    summary = store.get_observability_summary(
        max_daily_llm_calls=50,
        max_daily_vlm_calls=20,
        trend_limit=3,
        days_limit=7,
    )

    quota = summary["daily_quota"]
    assert quota["llm_used"] == 2
    assert quota["llm_limit"] == 50
    assert quota["llm_remaining"] == 48
    assert quota["llm_utilization_pct"] == 4.0
    assert quota["vlm_used"] == 1
    assert quota["vlm_limit"] == 20
    assert quota["vlm_remaining"] == 19
    assert quota["vlm_utilization_pct"] == 5.0
    assert quota["today_tokens"] == 3300

    routing = summary["routing_and_hitl"]
    assert routing["total_analyses"] == 4
    assert routing["fast_pass_count"] == 1
    assert routing["fast_pass_rate_pct"] == 25.0
    assert routing["vlm_reviewed_count"] == 1
    assert routing["vlm_routed_rate_pct"] == 25.0
    assert routing["vlm_triggered_count"] == 2
    assert routing["vlm_triggered_rate_pct"] == 50.0
    assert routing["confirmed_count"] == 1
    assert routing["rejected_count"] == 1
    assert routing["reviewed_count"] == 2
    assert routing["pending_count"] == 1
    assert routing["confirmation_rate_pct"] == 50.0

    perf = summary["performance"]
    assert perf["sample_size"] == 4
    assert perf["avg_latency_ms"] == 1490.6
    assert perf["p95_latency_ms"] == 3200.0
    assert perf["fast_pass_avg_latency_ms"] == 12.4
    assert perf["avg_tokens"] == 1000.0
    assert perf["total_cost_cny"] == 0.014

    assert len(summary["recent_trend"]) == 3
    assert len(summary["daily_history"]) == 1


def test_observability_empty_boundary_and_corrupt_usage_json(tmp_path: Path) -> None:
    db_path = tmp_path / "obs_empty.db"
    store = YmsSqliteStore(db_path)

    empty = store.get_observability_summary(max_daily_llm_calls=0, max_daily_vlm_calls=10)
    assert empty["daily_quota"]["llm_remaining"] == 0
    assert empty["daily_quota"]["llm_utilization_pct"] == 0.0
    assert empty["daily_quota"]["vlm_remaining"] == 10
    assert empty["routing_and_hitl"]["total_analyses"] == 0
    assert empty["routing_and_hitl"]["fast_pass_rate_pct"] == 0.0
    assert empty["routing_and_hitl"]["vlm_routed_rate_pct"] == 0.0
    assert empty["routing_and_hitl"]["confirmation_rate_pct"] is None
    assert empty["performance"]["avg_latency_ms"] is None
    assert empty["performance"]["p95_latency_ms"] is None
    assert empty["recent_trend"] == []
    assert empty["daily_history"] == []

    # Inject malformed usage_json + negative/NaN numbers directly via SQLite
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                analysis_id, wafer_id, lot_id, vision_route, final_pattern,
                yield_pct, status, report_json, trace_json, usage_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "YMS-CORRUPT-01",
                "W-ERR",
                "L-ERR",
                "",
                "none",
                90.0,
                "pending_review",
                "{}",
                "[]",
                "{bad-json",
                "2026-12-24T00:00:00+00:00",
                "2026-12-24T00:00:00+00:00",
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
                "YMS-NEG-02",
                "W-NEG",
                "L-NEG",
                "onnx_only",
                "Center",
                85.0,
                "pending_review",
                "{}",
                "[]",
                json.dumps({"total_latency_ms": -50, "total_tokens": -10, "estimated_cost_cny": -1}),
                "2026-12-24T00:01:00+00:00",
                "2026-12-24T00:01:00+00:00",
            ),
        )

    resilient = store.get_observability_summary(max_daily_llm_calls=5, max_daily_vlm_calls=5, trend_limit=999)
    assert resilient["routing_and_hitl"]["total_analyses"] == 2
    assert resilient["performance"]["avg_latency_ms"] is None
    assert len(resilient["recent_trend"]) == 2
    assert resilient["recent_trend"][0]["latency_ms"] == 0.0
    assert resilient["recent_trend"][0]["total_tokens"] == 0


def test_observability_api_write_readback_and_validation(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "obs_api.db"
    store = YmsSqliteStore(db_path)

    cfg = SimpleNamespace(
        deepseek_api_key="",
        deepseek_base_url="https://api.deepseek.com/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="https://open.bigmodel.cn/api/paas/v4",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=4,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=120,
        max_daily_vlm_calls=40,
        enable_offline_fallback=True,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: store)

    client = TestClient(app)

    # Negative query parameter validation
    assert client.get("/api/hub/observability?trend_limit=0").status_code == 422
    assert client.get("/api/hub/observability?trend_limit=99").status_code == 422
    assert client.get("/api/hub/observability?days_limit=0").status_code == 422

    # Write: trigger a real 0-Token fast-pass analysis via SSE
    wafers = client.get("/api/yms/lots/LOT-202612-06/wafers").json()["wafers"]
    wid = wafers[0]["wafer_id"]
    with client.stream("POST", "/api/yms/analyses/stream", json={"wafer_id": wid}) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "onnx_fast_pass" in body

    # Write: trigger an abnormal wafer offline fallback + confirm review
    with client.stream("POST", "/api/yms/analyses/stream", json={"wafer_id": "LOT-202612-01-W01"}) as resp:
        assert resp.status_code == 200
        deep_body = "".join(resp.iter_text())
    assert "event: done" in deep_body

    recent = client.get("/api/yms/analyses?limit=5").json()["analyses"]
    pending_item = next(a for a in recent if a["status"] == "pending_review")
    rev_resp = client.post(
        f"/api/yms/analyses/{pending_item['analysis_id']}/review",
        json={"decision": "confirmed"},
    )
    assert rev_resp.status_code == 200

    # Read-Back: verify /api/hub/observability reflects both newly persisted runs and review
    obs_resp = client.get("/api/hub/observability")
    assert obs_resp.status_code == 200
    obs = obs_resp.json()
    assert obs["models"]["deepseek_model"] == "deepseek-chat"
    assert obs["daily_quota"]["llm_limit"] == 120
    assert obs["daily_quota"]["vlm_limit"] == 40
    assert obs["routing_and_hitl"]["total_analyses"] == 2
    assert obs["routing_and_hitl"]["fast_pass_count"] == 1
    assert obs["routing_and_hitl"]["fast_pass_rate_pct"] == 50.0
    assert obs["routing_and_hitl"]["confirmed_count"] == 1
    assert obs["routing_and_hitl"]["confirmation_rate_pct"] == 100.0
    assert len(obs["recent_trend"]) == 2
    assert obs["recent_trend"][0]["wafer_id"] == wid
    assert obs["recent_trend"][1]["wafer_id"] == "LOT-202612-01-W01"


def test_agent_registry_view_observability_contract() -> None:
    src = (BASE_DIR / "frontend" / "src" / "components" / "AgentRegistryView.jsx").read_text(encoding="utf-8")
    for required in (
        "/api/hub/observability",
        "llm_remaining",
        "vlm_remaining",
        "fast_pass_rate_pct",
        "vlm_routed_rate_pct",
        "confirmation_rate_pct",
        "avg_latency_ms",
        "p95_latency_ms",
        "today_tokens",
        "recent_trend",
        "daily_history",
    ):
        assert required in src
    assert "JSON.stringify" not in src
