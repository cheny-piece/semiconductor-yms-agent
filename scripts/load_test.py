from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import numpy as np

from app.config import BASE_DIR


async def run_load_test(base_url: str = "http://127.0.0.1:8002", concurrency: int = 8, total_requests: int = 40) -> dict[str, Any]:
    """Measure concurrent QPS and P95 latency on deterministic 0-token fast-pass + /health endpoints."""
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    errors = 0

    async def _one(client: httpx.AsyncClient, idx: int) -> None:
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                if idx % 2 == 0:
                    r = await client.post(
                        f"{base_url}/api/yms/analyses/stream",
                        json={"wafer_id": "LOT-202612-06-W01"},
                    )
                    assert r.status_code == 200 and "onnx_fast_pass" in r.text
                else:
                    r = await client.get(f"{base_url}/api/yms/lots")
                    assert r.status_code == 200
            except Exception:
                errors += 1
            finally:
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    t_all = time.perf_counter()
    async with httpx.AsyncClient(timeout=20.0) as client:
        await asyncio.gather(*[_one(client, i) for i in range(total_requests)])
    elapsed_s = time.perf_counter() - t_all

    report = {
        "base_url": base_url,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "errors": errors,
        "error_rate": round(errors / total_requests, 4),
        "qps": round(total_requests / max(elapsed_s, 1e-6), 2),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "p99_ms": round(float(np.percentile(latencies_ms, 99)), 2),
    }
    out_path = BASE_DIR / "reports" / "load_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(asyncio.run(run_load_test()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
