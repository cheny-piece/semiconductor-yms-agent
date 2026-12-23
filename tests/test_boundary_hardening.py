from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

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
