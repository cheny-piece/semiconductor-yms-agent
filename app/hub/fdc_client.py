from __future__ import annotations

import asyncio
import math
import time
from typing import Any
from urllib.parse import quote

import httpx

from app.config import Settings, get_settings
from app.http_pool import borrow_async_client, borrow_sync_client
from app.hub.registry import load_registry_config


def _load_fdc_bridge_config(settings: Settings | None = None) -> dict[str, Any]:
    cfg = settings or get_settings()
    try:
        raw = load_registry_config(cfg.registry_path)
    except (FileNotFoundError, OSError, ValueError):
        return {}
    bridge = raw.get("fdc_equipment_bridge")
    return bridge if isinstance(bridge, dict) else {}


def list_fdc_bridge_targets(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Return normalized FDC equipment bridge mappings from agent_registry.json."""
    bridge = _load_fdc_bridge_config(settings=settings)
    targets: list[dict[str, Any]] = []
    for raw_step, step_map in bridge.items():
        if not isinstance(step_map, dict):
            continue
        step_id = str(raw_step).strip().upper()
        for raw_tool, tool_info in step_map.items():
            if not isinstance(tool_info, dict):
                continue
            tool_id = str(raw_tool).strip().upper()
            chambers = [
                str(c).strip().upper()
                for c in (tool_info.get("chambers") or [])
                if str(c).strip()
            ]
            raw_ch_exps = tool_info.get("chamber_experiments")
            chamber_experiments = (
                {
                    str(k).strip().upper(): str(v).strip()
                    for k, v in raw_ch_exps.items()
                    if str(k).strip() and str(v).strip()
                }
                if isinstance(raw_ch_exps, dict)
                else {}
            )
            targets.append(
                {
                    "step_id": step_id,
                    "tool_id": tool_id,
                    "profile_id": str(tool_info.get("profile_id") or "").strip(),
                    "machine_model": str(tool_info.get("machine_model") or "").strip(),
                    "preferred_experiment": str(tool_info.get("preferred_experiment") or "").strip(),
                    "chambers": chambers,
                    "chamber_experiments": chamber_experiments,
                }
            )
    targets.sort(key=lambda item: (item["step_id"], item["tool_id"]))
    return targets


def resolve_fdc_bridge_mapping(
    step_id: str,
    tool_id: str,
    chamber_id: str = "",
    settings: Settings | None = None,
) -> dict[str, Any] | None:
    step_norm = str(step_id or "").strip().upper()
    tool_norm = str(tool_id or "").strip().upper()
    ch_norm = str(chamber_id or "").strip().upper()
    if not step_norm or not tool_norm:
        return None

    bridge = _load_fdc_bridge_config(settings=settings)
    step_map = None
    for k, v in bridge.items():
        if str(k).strip().upper() == step_norm and isinstance(v, dict):
            step_map = v
            break
    if not step_map:
        return None

    tool_info = None
    for k, v in step_map.items():
        if str(k).strip().upper() == tool_norm and isinstance(v, dict):
            tool_info = v
            break
    if not tool_info:
        return None

    chambers = [
        str(c).strip().upper()
        for c in (tool_info.get("chambers") or [])
        if str(c).strip()
    ]
    if ch_norm and chambers and ch_norm not in chambers:
        return None

    raw_ch_exps = tool_info.get("chamber_experiments")
    chamber_experiments = (
        {
            str(k).strip().upper(): str(v).strip()
            for k, v in raw_ch_exps.items()
            if str(k).strip() and str(v).strip()
        }
        if isinstance(raw_ch_exps, dict)
        else {}
    )
    preferred_exp = (
        chamber_experiments.get(ch_norm)
        if ch_norm and ch_norm in chamber_experiments
        else str(tool_info.get("preferred_experiment") or "").strip()
    )

    resolved = dict(tool_info)
    resolved["step_id"] = step_norm
    resolved["tool_id"] = tool_norm
    resolved["chamber_id"] = ch_norm
    resolved["chambers"] = chambers
    resolved["chamber_experiments"] = chamber_experiments
    resolved["preferred_experiment"] = preferred_exp
    resolved["bridge_source"] = "agent_registry.json"
    return resolved


def _select_alarm_for_chamber(
    alarms: Any,
    exp_name: str,
    tool_id: str,
    chamber_id: str,
    mapping: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    """Select the best FDC alarm scoped by experiment, tool_id, and chamber_id."""
    if not isinstance(alarms, list):
        return None, "experiment_empty"

    exp_norm = str(exp_name or "").strip().lower()
    tool_norm = str(tool_id or "").strip().upper()
    ch_norm = str(chamber_id or "").strip().upper()

    scoped: list[dict[str, Any]] = []
    for item in alarms:
        if not isinstance(item, dict):
            continue
        item_exp = str(item.get("experiment") or "").strip().lower()
        if exp_norm and item_exp and item_exp != exp_norm:
            continue
        item_tool = str(item.get("tool_id") or item.get("tool") or "").strip().upper()
        if tool_norm and item_tool and item_tool != tool_norm:
            continue
        scoped.append(item)

    if not scoped:
        return None, "experiment_empty"

    if not ch_norm:
        return scoped[0], "tool_experiment_top"

    tagged = [a for a in scoped if str(a.get("chamber_id") or a.get("chamber") or "").strip()]
    exact = [
        a
        for a in tagged
        if str(a.get("chamber_id") or a.get("chamber") or "").strip().upper() == ch_norm
    ]
    if exact:
        return exact[0], "chamber_exact"

    untagged = [a for a in scoped if not str(a.get("chamber_id") or a.get("chamber") or "").strip()]
    if not untagged:
        return None, "chamber_no_alarm"

    # Optional chamber->wafer or chamber->subsystem hints in agent_registry.json.
    # Only match against untagged alarms so alarms explicitly tagged for another chamber can never leak.
    norm_wmap: dict[str, set[str]] = {}
    ch_wafer_map = mapping.get("chamber_wafer_map")
    if isinstance(ch_wafer_map, dict):
        norm_wmap = {
            str(k).strip().upper(): {
                str(w).strip().lower()
                for w in (v if isinstance(v, list) else ([v] if v is not None else []))
                if str(w).strip()
            }
            for k, v in ch_wafer_map.items()
            if str(k).strip()
        }
        if ch_norm in norm_wmap:
            matched_w = [
                a for a in untagged if str(a.get("wafer_id") or "").strip().lower() in norm_wmap[ch_norm]
            ]
            if matched_w:
                return matched_w[0], "chamber_profile_match"
            return None, "chamber_no_alarm"

    norm_smap: dict[str, set[str]] = {}
    ch_sub_map = mapping.get("chamber_subsystems")
    if isinstance(ch_sub_map, dict):
        norm_smap = {
            str(k).strip().upper(): {
                str(s).strip().lower()
                for s in (v if isinstance(v, list) else ([v] if v is not None else []))
                if str(s).strip()
            }
            for k, v in ch_sub_map.items()
            if str(k).strip()
        }
        if ch_norm in norm_smap:
            matched_s = [
                a for a in untagged if str(a.get("subsystem") or "").strip().lower() in norm_smap[ch_norm]
            ]
            if matched_s:
                return matched_s[0], "chamber_subsystem_match"
            return None, "chamber_no_alarm"

    # Exclude untagged alarms explicitly claimed by another chamber's wafer/subsystem profile.
    other_claimed_wafers = {w for k, ws in norm_wmap.items() if k != ch_norm for w in ws}
    other_claimed_subs = {s for k, ss in norm_smap.items() if k != ch_norm for s in ss}
    unclaimed_untagged = [
        a
        for a in untagged
        if str(a.get("wafer_id") or "").strip().lower() not in other_claimed_wafers
        and str(a.get("subsystem") or "").strip().lower() not in other_claimed_subs
    ]
    if unclaimed_untagged:
        return unclaimed_untagged[0], "experiment_top_alarm"
    return None, "chamber_no_alarm"


def _build_not_connected_result(step_id: str, tool_id: str, chamber_id: str) -> dict[str, Any]:
    return {
        "connected": False,
        "status": "not_connected",
        "step_id": step_id,
        "tool_id": tool_id,
        "chamber_id": chamber_id,
        "bridge_source": "agent_registry.json",
        "message": (
            f"工序 {step_id} / 机台 {tool_id}"
            + (f" / 腔室 {chamber_id}" if chamber_id else "")
            + " 暂未接入 FDC 实时传感器探针"
            "（当前仅对 config/agent_registry.json fdc_equipment_bridge 中注册的刻蚀机台开放探针联动）。"
        ),
    }


def _build_no_active_alarms_result(
    *,
    step_id: str,
    tool_id: str,
    chamber_id: str,
    exp_name: str,
    match_mode: str,
    mapping: dict[str, Any],
    started_at: float,
) -> dict[str, Any]:
    msg = (
        f"FDC 实时探针在线（{mapping['tool_id']} / 实验 {exp_name or 'all'}），"
        f"当前腔室 {chamber_id or '-'} 未检出活跃传感器异常告警。"
    )
    return {
        "connected": True,
        "status": "no_active_alarms",
        "step_id": step_id,
        "tool_id": tool_id,
        "chamber_id": chamber_id,
        "experiment": exp_name or None,
        "alarm_match_mode": match_mode,
        "bridge_source": "agent_registry.json",
        "machine_model": mapping.get("machine_model"),
        "message": msg,
        "latency_ms": round((time.perf_counter() - started_at) * 1000.0, 1),
    }


def _extract_cases_from_payload(raw_cases: Any) -> list[dict[str, Any]]:
    if isinstance(raw_cases, list):
        return [c for c in raw_cases if isinstance(c, dict)][:3]
    if isinstance(raw_cases, dict):
        items = raw_cases.get("cases") or raw_cases.get("items") or []
        return [c for c in items if isinstance(c, dict)][:3] if isinstance(items, list) else []
    return []


def _build_fdc_case_query(
    top_alarm: dict[str, Any] | None,
    *,
    detail: dict[str, Any] | None = None,
    tool_id: str = "",
    exp_name: str = "",
) -> str:
    """Build a non-empty semantic query from detected FDC anomaly signals so /api/knowledge/cases actually recalls."""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        if not isinstance(val, (str, int, float)) or isinstance(val, bool):
            return
        cleaned = str(val).strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            terms.append(cleaned)

    if isinstance(top_alarm, dict):
        _add(top_alarm.get("top_variable"))
        _add(top_alarm.get("subsystem"))

    if isinstance(detail, dict):
        raw_causal = detail.get("causal_analysis") or detail.get("causal_summary")
        if isinstance(raw_causal, dict):
            raw_roots = raw_causal.get("likely_upstream_roots")
            if isinstance(raw_roots, list):
                for root in raw_roots[:2]:
                    _add(root)
        raw_contribs = detail.get("top_contributors") or detail.get("anomalies")
        if isinstance(raw_contribs, list):
            for item in raw_contribs[:2]:
                if isinstance(item, dict):
                    _add(item.get("variable") or item.get("sensor"))
                    _add(item.get("subsystem"))
        raw_top_subs = detail.get("top_subsystems")
        if isinstance(raw_top_subs, list) and raw_top_subs:
            _add(raw_top_subs[0])
        elif isinstance(raw_top_subs, str):
            _add(raw_top_subs)

    if not terms:
        _add(tool_id)
        _add(exp_name)

    return " ".join(terms[:4])[:200]


def _pick_finite_float(*values: Any) -> float | None:
    """Return the first finite non-boolean float value, preserving legitimate 0.0."""
    for raw in values:
        if raw is None or isinstance(raw, bool):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(val):
            return val
    return None


def _build_fdc_anomaly_result(
    *,
    step_id: str,
    tool_id: str,
    chamber_id: str,
    exp_name: str,
    match_mode: str,
    fdc_wid: str,
    top_alarm: dict[str, Any],
    detail: dict[str, Any],
    cases: list[dict[str, Any]],
    mapping: dict[str, Any],
    started_at: float,
) -> dict[str, Any]:
    safe_detail = detail if isinstance(detail, dict) else {}
    raw_contributors = safe_detail.get("top_contributors") or safe_detail.get("anomalies") or []
    contributors = [c for c in raw_contributors if isinstance(c, dict)] if isinstance(raw_contributors, list) else []
    raw_causal = safe_detail.get("causal_analysis") or safe_detail.get("causal_summary") or {}
    causal = raw_causal if isinstance(raw_causal, dict) else {}
    raw_pca = safe_detail.get("multivariate") or safe_detail.get("pca") or {}
    pca = raw_pca if isinstance(raw_pca, dict) else {}
    raw_upstream_roots = causal.get("likely_upstream_roots")
    upstream_roots_list = (
        [str(x) for x in raw_upstream_roots if isinstance(x, (str, int, float)) and str(x).strip()]
        if isinstance(raw_upstream_roots, list)
        else []
    )
    upstream_subs = set(upstream_roots_list)
    raw_downstream_syms = causal.get("likely_downstream_symptoms")
    downstream_syms_list = (
        [str(x) for x in raw_downstream_syms if isinstance(x, (str, int, float)) and str(x).strip()]
        if isinstance(raw_downstream_syms, list)
        else []
    )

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
            "max_z": _pick_finite_float(a.get("z_score"), a.get("max_abs_z"), a.get("score")),
            "shape": a.get("shape") or a.get("pattern") or "",
            "shape_label": a.get("shape_label") or "",
            "role": "root" if is_root else "symptom",
        }
        if is_root:
            root_sensors.append(entry)
        else:
            downstream_sensors.append(entry)

    def _safe_sparkline_time_key(pt: dict[str, Any]) -> tuple[int, float]:
        raw_t = pt.get("time", 0.0)
        if isinstance(raw_t, bool) or raw_t is None:
            return (1, 0.0)
        try:
            t_val = float(raw_t)
            return (0, t_val) if math.isfinite(t_val) else (1, 0.0)
        except (TypeError, ValueError):
            return (1, 0.0)

    raw_plots = safe_detail.get("plot_series")
    safe_plots = raw_plots if isinstance(raw_plots, dict) else {}
    sparklines: list[dict[str, Any]] = []
    for s_name, pts in list(safe_plots.items())[:2]:
        if isinstance(pts, list) and pts:
            dict_pts = [p for p in pts if isinstance(p, dict)]
            if not dict_pts:
                continue
            sorted_pts = sorted(dict_pts, key=_safe_sparkline_time_key)
            stride = max(1, len(sorted_pts) // 48)
            sparklines.append({"name": s_name, "points": sorted_pts[::stride]})

    raw_det = safe_detail.get("detection")
    detection = raw_det if isinstance(raw_det, dict) else {}
    raw_top_subs = safe_detail.get("top_subsystems")
    fallback_sub = (
        str(raw_top_subs[0])
        if isinstance(raw_top_subs, list) and raw_top_subs
        else (raw_top_subs.strip() if isinstance(raw_top_subs, str) else "")
    )

    return {
        "connected": True,
        "status": "anomaly_detected",
        "step_id": step_id,
        "tool_id": tool_id,
        "chamber_id": chamber_id,
        "machine_model": mapping.get("machine_model"),
        "bridge_source": "agent_registry.json",
        "alarm_match_mode": match_mode,
        "fdc_wafer_id": fdc_wid,
        "experiment": top_alarm.get("experiment", exp_name),
        "health_index": _pick_finite_float(top_alarm.get("health_index"), detection.get("health_index")),
        "top_variable": top_alarm.get("top_variable"),
        "primary_subsystem": top_alarm.get("subsystem") or fallback_sub,
        "pca": {
            "t2": _pick_finite_float(pca.get("t2")),
            "spe": _pick_finite_float(pca.get("spe")),
            "t2_threshold": _pick_finite_float(pca.get("t2_threshold")),
            "spe_threshold": _pick_finite_float(pca.get("spe_threshold")),
            "is_mv_anomaly": pca.get("is_mv_anomaly"),
        },
        "root_cause_sensors": root_sensors[:4],
        "downstream_sensors": downstream_sensors[:4],
        "sparklines": sparklines,
        "causal_summary": {
            "likely_upstream_roots": upstream_roots_list,
            "likely_downstream_symptoms": downstream_syms_list,
        },
        "related_cases": cases,
        "latency_ms": round((time.perf_counter() - started_at) * 1000.0, 1),
    }


def _build_fdc_unreachable_result(
    *,
    step_id: str,
    tool_id: str,
    chamber_id: str,
    exp_name: str,
    mapping: dict[str, Any],
    base: str,
    exc: Exception,
    started_at: float,
) -> dict[str, Any]:
    return {
        "connected": False,
        "status": "fdc_unreachable",
        "step_id": step_id,
        "tool_id": tool_id,
        "chamber_id": chamber_id,
        "experiment": exp_name or None,
        "bridge_source": "agent_registry.json",
        "machine_model": mapping.get("machine_model"),
        "error": f"{type(exc).__name__}: {exc}",
        "message": f"FDC 远端服务（{base}）当前不可达或超时，已自动降级不影响 YMS 归因。",
        "latency_ms": round((time.perf_counter() - started_at) * 1000.0, 1),
    }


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
        return _build_not_connected_result(step_id, tool_id, chamber_id)

    base = cfg.fdc_base_url.rstrip("/")
    exp_name = str(mapping.get("preferred_experiment") or "").strip()
    t0 = time.perf_counter()
    try:
        with borrow_sync_client(timeout=httpx.Timeout(connect=2.5, read=4.5, write=3.0, pool=2.5)) as client:
            params = {"experiment": exp_name} if exp_name else None
            alarms_resp = client.get(f"{base}/api/alarms", params=params)
            alarms_resp.raise_for_status()
            alarms = alarms_resp.json()

            top_alarm, match_mode = _select_alarm_for_chamber(
                alarms=alarms,
                exp_name=exp_name,
                tool_id=mapping["tool_id"],
                chamber_id=mapping["chamber_id"],
                mapping=mapping,
            )
            if not top_alarm or not str(top_alarm.get("wafer_id") or "").strip():
                return _build_no_active_alarms_result(
                    step_id=step_id,
                    tool_id=tool_id,
                    chamber_id=chamber_id,
                    exp_name=exp_name,
                    match_mode=match_mode,
                    mapping=mapping,
                    started_at=t0,
                )

            fdc_wid = str(top_alarm["wafer_id"]).strip()

            wafer_resp = client.get(f"{base}/api/wafers/{quote(fdc_wid, safe='')}")
            wafer_resp.raise_for_status()
            detail = wafer_resp.json()

            cases: list[dict[str, Any]] = []
            case_query = _build_fdc_case_query(
                top_alarm,
                detail=detail if isinstance(detail, dict) else None,
                tool_id=mapping["tool_id"],
                exp_name=exp_name,
            )
            if case_query:
                try:
                    c_resp = client.get(f"{base}/api/knowledge/cases", params={"q": case_query})
                    if c_resp.status_code == 200:
                        cases = _extract_cases_from_payload(c_resp.json())
                except Exception:
                    cases = []

        return _build_fdc_anomaly_result(
            step_id=step_id,
            tool_id=tool_id,
            chamber_id=chamber_id,
            exp_name=exp_name,
            match_mode=match_mode,
            fdc_wid=fdc_wid,
            top_alarm=top_alarm,
            detail=detail,
            cases=cases,
            mapping=mapping,
            started_at=t0,
        )
    except Exception as exc:
        return _build_fdc_unreachable_result(
            step_id=step_id,
            tool_id=tool_id,
            chamber_id=chamber_id,
            exp_name=exp_name,
            mapping=mapping,
            base=base,
            exc=exc,
            started_at=t0,
        )


async def query_fdc_equipment_async(
    step_id: str,
    tool_id: str,
    chamber_id: str = "",
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Async non-blocking probe against semiconductor-fdc-agent (:8001) using pooled httpx.AsyncClient."""
    cfg = settings or get_settings()
    mapping = await asyncio.to_thread(resolve_fdc_bridge_mapping, step_id, tool_id, chamber_id, cfg)
    if mapping is None:
        return _build_not_connected_result(step_id, tool_id, chamber_id)

    base = cfg.fdc_base_url.rstrip("/")
    exp_name = str(mapping.get("preferred_experiment") or "").strip()
    t0 = time.perf_counter()
    try:
        async with borrow_async_client(timeout=httpx.Timeout(connect=2.5, read=4.5, write=3.0, pool=2.5)) as client:
            params = {"experiment": exp_name} if exp_name else None
            alarms_resp = await client.get(f"{base}/api/alarms", params=params)
            alarms_resp.raise_for_status()
            alarms = alarms_resp.json()

            top_alarm, match_mode = _select_alarm_for_chamber(
                alarms=alarms,
                exp_name=exp_name,
                tool_id=mapping["tool_id"],
                chamber_id=mapping["chamber_id"],
                mapping=mapping,
            )
            if not top_alarm or not str(top_alarm.get("wafer_id") or "").strip():
                return _build_no_active_alarms_result(
                    step_id=step_id,
                    tool_id=tool_id,
                    chamber_id=chamber_id,
                    exp_name=exp_name,
                    match_mode=match_mode,
                    mapping=mapping,
                    started_at=t0,
                )

            fdc_wid = str(top_alarm["wafer_id"]).strip()

            async def _fetch_wafer_detail() -> dict[str, Any]:
                w_resp = await client.get(f"{base}/api/wafers/{quote(fdc_wid, safe='')}")
                w_resp.raise_for_status()
                return w_resp.json()

            async def _fetch_related_cases(query_str: str) -> list[dict[str, Any]]:
                if not query_str:
                    return []
                try:
                    c_resp = await client.get(f"{base}/api/knowledge/cases", params={"q": query_str})
                    if c_resp.status_code == 200:
                        return _extract_cases_from_payload(c_resp.json())
                except Exception:
                    pass
                return []

            initial_query = _build_fdc_case_query(
                top_alarm,
                tool_id=mapping["tool_id"],
                exp_name=exp_name,
            )
            detail, cases = await asyncio.gather(
                _fetch_wafer_detail(),
                _fetch_related_cases(initial_query),
            )
            if not cases and isinstance(detail, dict):
                detail_query = _build_fdc_case_query(
                    top_alarm,
                    detail=detail,
                    tool_id=mapping["tool_id"],
                    exp_name=exp_name,
                )
                if detail_query and detail_query != initial_query:
                    cases = await _fetch_related_cases(detail_query)

        return _build_fdc_anomaly_result(
            step_id=step_id,
            tool_id=tool_id,
            chamber_id=chamber_id,
            exp_name=exp_name,
            match_mode=match_mode,
            fdc_wid=fdc_wid,
            top_alarm=top_alarm,
            detail=detail,
            cases=cases,
            mapping=mapping,
            started_at=t0,
        )
    except Exception as exc:
        return _build_fdc_unreachable_result(
            step_id=step_id,
            tool_id=tool_id,
            chamber_id=chamber_id,
            exp_name=exp_name,
            mapping=mapping,
            base=base,
            exc=exc,
            started_at=t0,
        )
