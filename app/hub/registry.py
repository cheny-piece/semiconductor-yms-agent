from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

from app.config import BASE_DIR, Settings, get_settings
from app.http_pool import borrow_async_client

DEFAULT_REGISTRY_PATH = BASE_DIR / "config" / "agent_registry.json"


def load_registry_config(registry_path: Path | None = None) -> dict[str, Any]:
    path = registry_path or DEFAULT_REGISTRY_PATH
    return json.loads(path.read_text(encoding="utf-8"))


async def _probe_external_agent(agent: dict[str, Any], settings: Settings) -> dict[str, Any]:
    base_url = settings.fdc_base_url if agent["id"] == "fdc-agent" else str(agent.get("default_base_url", ""))
    health_ep = str((agent.get("endpoints") or {}).get("health", "/health"))
    url = f"{base_url.rstrip('/')}{health_ep}"

    t0 = time.perf_counter()
    try:
        async with borrow_async_client(timeout=2.5) as client:
            resp = await client.get(url)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if resp.status_code == 200:
                return {
                    **agent,
                    "live_status": "online",
                    "latency_ms": latency_ms,
                    "health_detail": resp.json() if "application/json" in resp.headers.get("content-type", "") else {},
                }
            return {
                **agent,
                "live_status": "degraded",
                "latency_ms": latency_ms,
                "error": f"HTTP {resp.status_code}",
            }
    except Exception as exc:
        return {
            **agent,
            "live_status": "offline",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "error": type(exc).__name__,
        }


async def get_hub_agents_status(settings: Settings | None = None) -> dict[str, Any]:
    cfg = settings or get_settings()
    raw = load_registry_config(cfg.registry_path)
    agents = raw.get("agents") or []

    results: list[dict[str, Any]] = []
    ext_tasks: list[tuple[int, Any]] = []

    for idx, ag in enumerate(agents):
        kind = ag.get("kind")
        if kind == "builtin":
            results.append({**ag, "live_status": "online", "latency_ms": 0.5})
        elif kind == "pluggable_slot":
            results.append({**ag, "live_status": "pluggable", "latency_ms": None})
        elif kind == "external_service":
            results.append({})  # placeholder
            ext_tasks.append((idx, _probe_external_agent(ag, cfg)))
        else:
            results.append({**ag, "live_status": "unknown", "latency_ms": None})

    if ext_tasks:
        probed = await asyncio.gather(*(t for _, t in ext_tasks))
        for (idx, _), res in zip(ext_tasks, probed):
            results[idx] = res

    bridge = raw.get("fdc_equipment_bridge")
    fdc_bridge_tools: list[str] = []
    if isinstance(bridge, dict):
        tool_set = {
            str(tool_id).strip().upper()
            for step_map in bridge.values()
            if isinstance(step_map, dict)
            for tool_id in step_map.keys()
            if str(tool_id).strip()
        }
        fdc_bridge_tools = sorted(tool_set)

    return {
        "platform_name": raw.get("platform_name", "Fab AI Agent Hub"),
        "schema_version": raw.get("schema_version", "a2a-fab-v1"),
        "online_count": sum(1 for a in results if a.get("live_status") == "online"),
        "total_registered": len(results),
        "fdc_bridge_tools": fdc_bridge_tools,
        "agents": results,
    }
