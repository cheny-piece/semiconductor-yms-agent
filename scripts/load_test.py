from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import httpx
import numpy as np

from app.config import BASE_DIR, get_settings
from app.http_pool import close_shared_async_clients, close_shared_sync_client


async def run_load_test(
    base_url: str = "http://127.0.0.1:8002",
    concurrency: int = 8,
    total_requests: int = 40,
    *,
    in_process: bool = False,
    include_stream_writes: bool | None = None,
    write_report: bool = True,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Measure concurrent QPS and P95 latency safely without polluting production SQLite.

    - In remote mode (`in_process=False`), defaults to read-only endpoints (`/health` + `/api/yms/lots`)
      unless `include_stream_writes=True` is explicitly opted in.
    - In isolated in-process ASGI mode (`in_process=True`), uses a temporary SQLite database and defaults
      `include_stream_writes=True` to benchmark the deterministic 0-token fast-pass stream + `/api/yms/lots`.
    """
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("concurrency must be a positive integer.")
    if isinstance(total_requests, bool) or not isinstance(total_requests, int) or total_requests < 1:
        raise ValueError("total_requests must be a positive integer.")

    use_stream_writes = in_process if include_stream_writes is None else bool(include_stream_writes)
    clean_base = base_url.rstrip("/") or "http://127.0.0.1:8002"
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    errors = 0

    async def _one(client: httpx.AsyncClient, idx: int) -> None:
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                if idx % 2 == 0:
                    if use_stream_writes:
                        r = await client.post(
                            f"{clean_base}/api/yms/analyses/stream",
                            json={"wafer_id": "LOT-202612-06-W01"},
                        )
                        if r.status_code != 200 or "onnx_fast_pass" not in r.text:
                            errors += 1
                    else:
                        r = await client.get(f"{clean_base}/health")
                        if r.status_code != 200 or r.json().get("status") != "ok":
                            errors += 1
                else:
                    r = await client.get(f"{clean_base}/api/yms/lots")
                    if r.status_code != 200:
                        errors += 1
            except Exception:
                errors += 1
            finally:
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    t_all = time.perf_counter()
    with ExitStack() as stack:
        client_kwargs: dict[str, Any] = {"timeout": 20.0}
        restore_main_attrs: list[tuple[Any, str, Any]] = []
        if in_process:
            import app.main as main_mod
            from app.db.sqlite_store import YmsSqliteStore

            tmp_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="yms_load_test_"))
            iso_db = Path(tmp_dir) / "load_test.db"
            iso_cfg = replace(get_settings(), sqlite_path=iso_db)
            iso_sdb = YmsSqliteStore(iso_db)
            restore_main_attrs.append((main_mod, "get_settings", main_mod.get_settings))
            restore_main_attrs.append((main_mod.YmsSqliteStore, "from_settings", main_mod.YmsSqliteStore.from_settings))
            main_mod.get_settings = lambda: iso_cfg  # type: ignore[assignment]
            main_mod.YmsSqliteStore.from_settings = classmethod(lambda cls, _cfg=None: iso_sdb)  # type: ignore[assignment]
            client_kwargs["transport"] = httpx.ASGITransport(app=main_mod.app)
            clean_base = "http://testserver"

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                await asyncio.gather(*[_one(client, i) for i in range(total_requests)])
        finally:
            for obj, attr, orig in reversed(restore_main_attrs):
                setattr(obj, attr, orig)
            if in_process:
                await close_shared_async_clients()
                close_shared_sync_client()

    elapsed_s = time.perf_counter() - t_all
    report = {
        "base_url": clean_base,
        "mode": "in_process_isolated" if in_process else ("remote_with_stream_writes" if use_stream_writes else "remote_readonly"),
        "concurrency": concurrency,
        "total_requests": total_requests,
        "errors": errors,
        "error_rate": round(errors / total_requests, 4),
        "qps": round(total_requests / max(elapsed_s, 1e-6), 2),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "p99_ms": round(float(np.percentile(latencies_ms, 99)), 2) if latencies_ms else 0.0,
    }
    if write_report:
        out_path = output_path or (BASE_DIR / "reports" / "load_test.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent load test for semiconductor-yms-agent.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8002")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--total-requests", type=int, default=40)
    parser.add_argument("--in-process", action="store_true", help="Run against in-process ASGI app with isolated temp SQLite.")
    parser.add_argument("--include-stream-writes", action="store_true", help="Include POST /api/yms/analyses/stream against remote base_url.")
    parser.add_argument("--no-write-report", action="store_true", help="Do not overwrite reports/load_test.json.")
    args = parser.parse_args()
    res = asyncio.run(
        run_load_test(
            base_url=args.base_url,
            concurrency=args.concurrency,
            total_requests=args.total_requests,
            in_process=args.in_process,
            include_stream_writes=True if args.include_stream_writes else None,
            write_report=not args.no_write_report,
        )
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
