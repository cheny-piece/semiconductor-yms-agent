from __future__ import annotations

import asyncio
from pathlib import Path
import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
import numpy as np

from app.agent import graph as graph_mod
from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import BASE_DIR, get_settings
from app.db.sqlite_store import YmsSqliteStore
from app.http_pool import (
    borrow_async_client,
    borrow_sync_client,
    close_shared_async_clients,
    close_shared_sync_client,
)
from app.main import app


def test_get_settings_lru_cache_and_clear() -> None:
    get_settings.cache_clear()
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2

    get_settings.cache_clear()
    s3 = get_settings()
    assert s3 == s1
    assert s3 is not s1


def test_http_pool_reuses_clients_and_handles_closed_recovery() -> None:
    async def _run() -> None:
        # Boundary: closing empty pool is a safe no-op
        await close_shared_async_clients()

        async with borrow_async_client(timeout=12.0) as c1:
            async with borrow_async_client(timeout=25.0) as c2:
                assert c1._client is c2._client
                assert c1._with_timeout({})["timeout"] == 12.0
                assert c2._with_timeout({})["timeout"] == 25.0
                raw_first = c1._client

        # Boundary: if underlying client is closed unexpectedly, pool recreates a fresh one
        await raw_first.aclose()
        async with borrow_async_client(timeout=10.0) as c3:
            assert c3._client is not raw_first
            assert not c3._client.is_closed

        await close_shared_async_clients()
        assert raw_first.is_closed

    asyncio.run(_run())

    # Sync pool reuse & recovery
    close_shared_sync_client()
    with borrow_sync_client(timeout=5.0) as s1:
        with borrow_sync_client(timeout=8.0) as s2:
            assert s1._client is s2._client
            raw_sync = s1._client
    close_shared_sync_client()
    assert raw_sync.is_closed


def test_http_pool_respects_monkeypatch(monkeypatch) -> None:
    closed_flag = False

    class _FakeAsync:
        def __init__(self, *args, **kwargs) -> None:
            self.timeout = kwargs.get("timeout")

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            nonlocal closed_flag
            closed_flag = True
            return False

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsync)

    async def _check() -> None:
        async with borrow_async_client(timeout=7.5) as client:
            assert isinstance(client, _FakeAsync)
            assert client.timeout == 7.5

    asyncio.run(_check())
    assert closed_flag is True


def test_sqlite_schema_cache_and_recreation(tmp_path) -> None:
    db_path = tmp_path / "cached_schema.db"
    s1 = YmsSqliteStore(db_path)
    s2 = YmsSqliteStore(db_path)
    assert s1.is_ready() and s2.is_ready()

    # If file is deleted at the same path, re-instantiating re-creates schema safely
    db_path.unlink()
    s3 = YmsSqliteStore(db_path)
    assert s3.is_ready()
    assert s3.list_recent_analyses(limit=5) == []


def test_lifespan_startup_shutdown_and_sse_contract() -> None:
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert body["onnx_ready"] is True
        assert body["duckdb_ready"] is True
        assert body["sqlite_ready"] is True

        # Happy path: normal wafer fast-pass over lifespan-managed app
        wafers = client.get("/api/yms/lots/LOT-202612-06/wafers").json()["wafers"]
        wid = wafers[0]["wafer_id"]
        with client.stream("POST", "/api/yms/analyses/stream", json={"wafer_id": wid}) as resp:
            assert resp.status_code == 200
            text = "".join(resp.iter_text())
        assert "event: classify" in text
        assert "event: done" in text
        assert "onnx_fast_pass" in text


def test_stream_yms_analysis_offloads_blocking_work_and_persists(tmp_path) -> None:
    db_path = tmp_path / "thread_offload.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    wafer_map = np.asarray(rec["wafer_map"], dtype=np.uint8)

    cfg = SimpleNamespace(
        deepseek_api_key="",
        deepseek_base_url="https://api.deepseek.com/v1",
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
        max_agent_steps=4,
    )

    observed_worker_threads: set[int] = set()
    orig_commonality = graph_mod.run_lot_commonality_analysis

    def _spy_commonality(*args, **kwargs):
        observed_worker_threads.add(threading.get_ident())
        return orig_commonality(*args, **kwargs)

    async def _run() -> dict:
        main_tid = threading.get_ident()
        events: list[dict] = []
        orig_ref = graph_mod.run_lot_commonality_analysis
        graph_mod.run_lot_commonality_analysis = _spy_commonality
        try:
            async for evt in graph_mod.stream_yms_analysis(
                wafer_map=wafer_map,
                wafer_id=rec["wafer_id"],
                lot_id=rec["lot_id"],
                force_deep=True,
                settings=cfg,
                duckdb_store=ddb,
                sqlite_store=sdb,
            ):
                events.append(evt)
        finally:
            graph_mod.run_lot_commonality_analysis = orig_ref

        assert observed_worker_threads, "Expected commonality analysis to run in worker thread"
        assert main_tid not in observed_worker_threads
        done_evt = next(e for e in events if e["event"] == "done")
        return done_evt["data"]

    done_data = asyncio.run(_run())
    assert done_data["wafer_id"] == rec["wafer_id"]
    assert done_data["report"]["defect_pattern"]
    assert done_data["report"]["executive_summary"]
    assert done_data["usage"]["total_latency_ms"] >= 0

    # Write -> Read-back verification in isolated SQLite
    saved = sdb.get_analysis(done_data["analysis_id"])
    assert saved is not None
    assert saved["wafer_id"] == rec["wafer_id"]
    assert saved["report"]["defect_pattern"] == done_data["report"]["defect_pattern"]
