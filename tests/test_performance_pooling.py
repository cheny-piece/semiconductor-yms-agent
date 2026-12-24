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


def test_http_pool_facade_methods_timeouts_and_sync_recovery(monkeypatch) -> None:
    import app.http_pool as http_pool

    recorded_async: list[tuple[str, str, float | None]] = []

    def _async_handler(request: httpx.Request) -> httpx.Response:
        timeout_ext = request.extensions.get("timeout", {})
        recorded_async.append((request.method, request.url.path, timeout_ext.get("read")))
        return httpx.Response(200, json={"method": request.method, "path": request.url.path})

    async def _exercise_async_facade() -> None:
        loop = asyncio.get_running_loop()
        await close_shared_async_clients()
        mock_async_client = httpx.AsyncClient(transport=httpx.MockTransport(_async_handler))
        http_pool._LOOP_CLIENTS[loop] = mock_async_client
        try:
            async with borrow_async_client(timeout=15.0) as view:
                assert view._with_timeout({"timeout": 3.0})["timeout"] == 3.0
                r_get = await view.get("https://pool.invalid/items")
                r_post = await view.post("https://pool.invalid/items", json={"a": 1}, timeout=4.0)
                r_put = await view.put("https://pool.invalid/items/1", json={"a": 2})
                r_del = await view.delete("https://pool.invalid/items/1")
                r_req = await view.request("PATCH", "https://pool.invalid/items/1")
                async with view.stream("GET", "https://pool.invalid/stream") as r_stream:
                    assert r_stream.status_code == 200
                assert all(r.status_code == 200 for r in (r_get, r_post, r_put, r_del, r_req))
        finally:
            await close_shared_async_clients()
        assert mock_async_client.is_closed

    asyncio.run(_exercise_async_facade())
    assert [m for m, _, _ in recorded_async] == ["GET", "POST", "PUT", "DELETE", "PATCH", "GET"]

    # Sync facade methods + closed-client recovery + monkeypatch branch
    recorded_sync: list[tuple[str, str]] = []

    def _sync_handler(request: httpx.Request) -> httpx.Response:
        recorded_sync.append((request.method, request.url.path))
        return httpx.Response(200, json={"ok": True})

    close_shared_sync_client()
    mock_sync_client = httpx.Client(transport=httpx.MockTransport(_sync_handler))
    http_pool._SYNC_CLIENT = mock_sync_client
    try:
        with borrow_sync_client(timeout=6.0) as s_view:
            assert s_view._with_timeout({"timeout": 2.0})["timeout"] == 2.0
            assert s_view.get("https://pool.invalid/alarms").status_code == 200
            assert s_view.post("https://pool.invalid/alarms", json={"q": 1}, timeout=2.0).status_code == 200
    finally:
        close_shared_sync_client()
    assert mock_sync_client.is_closed
    assert recorded_sync == [("GET", "/alarms"), ("POST", "/alarms")]

    # Closed sync client recovery
    with borrow_sync_client(timeout=5.0) as s_first:
        raw_first = s_first._client
    raw_first.close()
    try:
        with borrow_sync_client(timeout=5.0) as s_recreated:
            assert s_recreated._client is not raw_first
            assert not s_recreated._client.is_closed
    finally:
        close_shared_sync_client()

    # Monkeypatched httpx.Client branch
    sync_closed = False

    class _FakeSync:
        def __init__(self, *args, **kwargs) -> None:
            self.timeout = kwargs.get("timeout")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            nonlocal sync_closed
            sync_closed = True
            return False

    monkeypatch.setattr(httpx, "Client", _FakeSync)
    with borrow_sync_client(timeout=4.5) as fake_sync:
        assert isinstance(fake_sync, _FakeSync)
        assert fake_sync.timeout == 4.5
    assert sync_closed is True
