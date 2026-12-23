from __future__ import annotations

import time
from typing import Any

import httpx

from app.config import Settings, get_settings
from app.http_pool import borrow_sync_client
from app.hub.registry import load_registry_config


def resolve_fdc_bridge_mapping(
    step_id: str,
    tool_id: str,
    chamber_id: str = "",
    settings: Settings | None = None,
) -> dict[str, Any] | None:
    cfg = settings or get_settings()
    raw = load_registry_config(cfg.registry_path)
    bridge = raw.get("fdc_equipment_bridge") or {}
    step_map = bridge.get(step_id.strip().upper()) or {}
    tool_info = step_map.get(tool_id.strip().upper())
    if not tool_info:
        return None
    if chamber_id and tool_info.get("chambers") and chamber_id.strip().upper() not in tool_info["chambers"]:
        return None
    return tool_info


def query_fdc_equipment_sync(
    step_id: str,
    tool_id: str,
    chamber_id: str = "",
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Query the live semiconductor-fdc-agent (:8001) for real LAM 9600 sensor & causal diagnostics."""
    cfg = settings or get_settings()
    mapping = resolve_fdc_bridge_mapping(step_id, tool_id, chamber_id, settings=cfg)
    if mapping is None:
        return {
            "connected": False,
            "status": "not_connected",
            "step_id": step_id,
            "tool_id": tool_id,
            "chamber_id": chamber_id,
            "message": (
                f"工序 {step_id} / 机台 {tool_id} 暂未接入 FDC 实时传感器探针"
                "（当前已接入 ETCH_MAIN 刻蚀 LAM 9600 探针，其他工序可通过 config/agent_registry.json 插件式扩展）。"
            ),
        }

    base = cfg.fdc_base_url.rstrip("/")
    t0 = time.perf_counter()
    try:
        with borrow_sync_client(timeout=httpx.Timeout(connect=2.5, read=4.5, write=3.0, pool=2.5)) as client:
            exp_name = mapping.get("preferred_experiment", "l29")
            alarms_resp = client.get(f"{base}/api/alarms", params={"experiment": exp_name})
            alarms_resp.raise_for_status()
            alarms = alarms_resp.json()
            if not alarms:
                alarms_resp = client.get(f"{base}/api/alarms")
                alarms_resp.raise_for_status()
                alarms = alarms_resp.json()

            if not alarms:
                return {
                    "connected": True,
                    "status": "no_active_alarms",
                    "step_id": step_id,
                    "tool_id": tool_id,
                    "chamber_id": chamber_id,
                    "machine_model": mapping.get("machine_model"),
                    "message": "FDC 实时探针在线，当前未检出活跃传感器异常告警。",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }

            top_alarm = alarms[0]
            fdc_wid = str(top_alarm["wafer_id"])

            wafer_resp = client.get(f"{base}/api/wafers/{fdc_wid}")
            wafer_resp.raise_for_status()
            detail = wafer_resp.json()

            cases: list[dict[str, Any]] = []
            try:
                c_resp = client.get(f"{base}/api/knowledge/cases", params={"q": ""})
                if c_resp.status_code == 200:
                    raw_cases = c_resp.json()
                    if isinstance(raw_cases, list):
                        cases = raw_cases[:3]
                    elif isinstance(raw_cases, dict):
                        cases = (raw_cases.get("cases") or raw_cases.get("items") or [])[:3]
            except Exception:
                cases = []

        # Extract compact, grounded sensor & causal summary (matches LAM 9600 /api/wafers/{id} schema)
        contributors = detail.get("top_contributors") or detail.get("anomalies") or []
        causal = detail.get("causal_analysis") or detail.get("causal_summary") or {}
        pca = detail.get("multivariate") or detail.get("pca") or {}
        upstream_subs = set(causal.get("likely_upstream_roots") or [])

        root_sensors = []
        downstream_sensors = []
        for a in contributors[:8]:
            var_name = a.get("variable") or a.get("sensor") or ""
            sub = str(a.get("subsystem") or "")
            is_root = (sub in upstream_subs) if upstream_subs else (len(root_sensors) < 2)
            entry = {
                "variable": var_name,
                "subsystem": sub,
                "step": a.get("step"),
                "max_z": a.get("z_score") or a.get("max_abs_z") or a.get("score"),
                "shape": a.get("shape") or a.get("pattern") or "",
                "shape_label": a.get("shape_label") or "",
                "role": "root" if is_root else "symptom",
            }
            if is_root:
                root_sensors.append(entry)
            else:
                downstream_sensors.append(entry)

        # Build sorted sparkline series for top 2 abnormal channels so FdcDrawer shows real waveforms
        raw_plots = detail.get("plot_series") or {}
        sparklines: list[dict[str, Any]] = []
        for s_name, pts in list(raw_plots.items())[:2]:
            if isinstance(pts, list) and pts:
                sorted_pts = sorted(pts, key=lambda p: float(p.get("time", 0.0)))
                # Downsample to <=48 points for crisp lightweight drawer rendering
                stride = max(1, len(sorted_pts) // 48)
                sparklines.append({"name": s_name, "points": sorted_pts[::stride]})

        return {
            "connected": True,
            "status": "anomaly_detected",
            "step_id": step_id,
            "tool_id": tool_id,
            "chamber_id": chamber_id,
            "machine_model": mapping.get("machine_model"),
            "fdc_wafer_id": fdc_wid,
            "experiment": top_alarm.get("experiment", exp_name),
            "health_index": top_alarm.get("health_index", (detail.get("detection") or {}).get("health_index")),
            "top_variable": top_alarm.get("top_variable"),
            "primary_subsystem": top_alarm.get("subsystem") or ((detail.get("top_subsystems") or [""])[0]),
            "pca": {
                "t2": pca.get("t2"),
                "spe": pca.get("spe"),
                "t2_threshold": pca.get("t2_threshold"),
                "spe_threshold": pca.get("spe_threshold"),
                "is_mv_anomaly": pca.get("is_mv_anomaly"),
            },
            "root_cause_sensors": root_sensors[:4],
            "downstream_sensors": downstream_sensors[:4],
            "sparklines": sparklines,
            "causal_summary": {
                "likely_upstream_roots": causal.get("likely_upstream_roots") or [],
                "likely_downstream_symptoms": causal.get("likely_downstream_symptoms") or [],
            },
            "related_cases": cases,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    except Exception as exc:
        return {
            "connected": False,
            "status": "fdc_unreachable",
            "step_id": step_id,
            "tool_id": tool_id,
            "chamber_id": chamber_id,
            "machine_model": mapping.get("machine_model"),
            "error": f"{type(exc).__name__}: {exc}",
            "message": f"FDC 远端服务（{base}）当前不可达或超时，已自动降级不影响 YMS 归因。",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
