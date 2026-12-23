from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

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

    monkeypatch.setattr(vlm_reviewer.httpx, "AsyncClient", _FakeAsyncClient)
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
        ("POST", "/fdc-proxy/api/analyses/A-123/promote-case"),
    ]
    for method, path in allowed_no_admin:
        resp = client.request(method, path, headers={"X-API-Key": "attacker-spoof"})
        assert resp.status_code == 200
        _, _, fwd_headers = upstream_calls[-1]
        assert not any(k.lower() == "x-api-key" for k in fwd_headers)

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
