from __future__ import annotations

import asyncio
from collections import OrderedDict
from copy import deepcopy
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from app.config import BASE_DIR, Settings, get_settings
from app.http_pool import borrow_async_client

DEFAULT_REGISTRY_PATH = BASE_DIR / "config" / "agent_registry.json"
_REGISTRY_CACHE_LOCK = threading.Lock()
_REGISTRY_CACHE: OrderedDict[tuple[str, int, int, int], dict[str, Any]] = OrderedDict()
_MAX_REGISTRY_CACHE_ENTRIES = 16


def clear_registry_cache() -> None:
    """Clear the in-process mtime-keyed agent_registry.json cache."""
    with _REGISTRY_CACHE_LOCK:
        _REGISTRY_CACHE.clear()


def load_registry_config(registry_path: Path | None = None) -> dict[str, Any]:
    path = registry_path or DEFAULT_REGISTRY_PATH
    try:
        st = path.stat()
        sig = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size), int(st.st_ctime_ns))
    except OSError:
        return {}

    with _REGISTRY_CACHE_LOCK:
        cached = _REGISTRY_CACHE.get(sig)
        if cached is not None:
            _REGISTRY_CACHE.move_to_end(sig)
            return deepcopy(cached)

    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            return {}
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}

    with _REGISTRY_CACHE_LOCK:
        _REGISTRY_CACHE[sig] = parsed
        _REGISTRY_CACHE.move_to_end(sig)
        while len(_REGISTRY_CACHE) > _MAX_REGISTRY_CACHE_ENTRIES:
            _REGISTRY_CACHE.popitem(last=False)
    return deepcopy(parsed)


_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _resolve_external_base_url(agent: dict[str, Any], settings: Settings) -> str:
    """Resolve external service base URL via env_base_url_key (with Settings compatibility) then default_base_url."""
    agent_id = str(agent.get("id") or "").strip()
    raw_env_key = agent.get("env_base_url_key")
    env_key = raw_env_key.strip() if isinstance(raw_env_key, str) else ""

    if env_key and _ENV_KEY_RE.fullmatch(env_key):
        if env_key == "FDC_BASE_URL":
            env_val = os.getenv(env_key, "").strip()
            settings_fdc = str(getattr(settings, "fdc_base_url", "") or "").strip()
            if settings_fdc and settings_fdc != "http://127.0.0.1:8001":
                return settings_fdc
            if env_val:
                return env_val
            if settings_fdc:
                return settings_fdc
        else:
            env_val = os.getenv(env_key, "").strip()
            if env_val:
                return env_val

    if agent_id == "fdc-agent":
        settings_fdc = str(getattr(settings, "fdc_base_url", "") or "").strip()
        if settings_fdc:
            return settings_fdc

    default_url = agent.get("default_base_url")
    return default_url.strip() if isinstance(default_url, str) else ""


async def _probe_external_agent(agent: dict[str, Any], settings: Settings) -> dict[str, Any]:
    base_url = _resolve_external_base_url(agent, settings)
    if not base_url:
        return {
            **agent,
            "live_status": "offline",
            "latency_ms": 0.0,
            "error": "MissingBaseUrl",
        }
    endpoints = agent.get("endpoints") if isinstance(agent.get("endpoints"), dict) else {}
    health_ep = str(endpoints.get("health", "/health") or "/health")
    if not health_ep.startswith("/"):
        health_ep = f"/{health_ep}"
    url = f"{base_url.rstrip('/')}{health_ep}"

    t0 = time.perf_counter()
    try:
        async with borrow_async_client(timeout=2.5) as client:
            resp = await client.get(url)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if resp.status_code == 200:
                health_detail: dict[str, Any] = {}
                if "application/json" in resp.headers.get("content-type", ""):
                    try:
                        parsed_detail = resp.json()
                        if isinstance(parsed_detail, dict):
                            health_detail = parsed_detail
                    except (json.JSONDecodeError, ValueError, TypeError):
                        health_detail = {}
                return {
                    **agent,
                    "live_status": "online",
                    "latency_ms": latency_ms,
                    "health_detail": health_detail,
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
    raw = await asyncio.to_thread(load_registry_config, cfg.registry_path)
    raw_agents = raw.get("agents")
    agents = [ag for ag in raw_agents if isinstance(ag, dict)] if isinstance(raw_agents, list) else []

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
