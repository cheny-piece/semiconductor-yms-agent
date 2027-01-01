from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json
import math
import re
import threading
from typing import Any, Literal, Optional
from urllib.parse import parse_qsl, urlparse
from weakref import WeakKeyDictionary

import duckdb
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, Field, ValidationError

from app.agent.bad_case_replay import run_bad_case_replay
from app.agent.graph import stream_yms_analysis
from app.agent.knowledge import YMS_KNOWLEDGE_DOCS, compact_documents_for_llm, search_knowledge_and_cases
from app.agent.verifier import render_8d_markdown
from app.analytics.duckdb_store import YmsDuckDBStore
from app.analytics.sim_sandbox import (
    get_sim_sandbox_store,
    inject_sim_lot,
    is_sim_lot_id,
    is_sim_wafer_id,
    list_sim_lots,
    reset_sim_sandbox,
)
from app.config import get_settings
from app.db.sqlite_store import ReviewStateError, YmsSqliteStore
from app.http_pool import (
    borrow_async_client,
    borrow_async_sse_client,
    close_shared_async_clients,
    close_shared_sync_client,
    is_async_client_mocked,
)
from app.hub.fdc_client import query_fdc_equipment_async
from app.hub.registry import get_hub_agents_status
from app.utils import (
    CUSTOM_UPLOAD_LOT_ID,
    exceeds_json_nesting_depth,
    normalize_lot_id,
    normalize_message_content,
    safe_nonneg_int,
    sanitize_json_value,
)
from app.vision.features import parse_wafer_csv
from app.vision.onnx_infer import WaferOnnxClassifier


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg = get_settings()
    try:
        await asyncio.to_thread(YmsSqliteStore.from_settings, cfg)
    except Exception:
        pass
    try:
        await asyncio.to_thread(WaferOnnxClassifier.get_instance, cfg)
    except Exception:
        pass
    yield
    await close_shared_async_clients()
    close_shared_sync_client()


class _SSESafeGZipAndCacheMiddleware:
    """Apply GZip compression to normal HTTP payloads while bypassing SSE streams and caching hashed Vite assets."""

    def __init__(self, app_asgi: Any, minimum_size: int = 500) -> None:
        self.app = app_asgi
        self.gzip_app = GZipMiddleware(app_asgi, minimum_size=minimum_size)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path") or "")
        accept_hdr = ""
        for k, v in scope.get("headers") or ():
            if k.lower() == b"accept":
                accept_hdr = v.decode("latin-1", errors="ignore").lower()
                break

        if path.rstrip("/").endswith("/stream") or "text/event-stream" in accept_hdr:
            await self.app(scope, receive, send)
            return

        if path.startswith("/assets/"):
            async def _send_with_immutable_cache(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.start" and int(message.get("status", 0)) == 200:
                    headers = list(message.get("headers") or ())
                    if not any(k.lower() == b"cache-control" for k, _ in headers):
                        headers.append((b"cache-control", b"public, max-age=31536000, immutable"))
                        message = {**message, "headers": headers}
                await send(message)

            await self.gzip_app(scope, receive, _send_with_immutable_cache)
            return

        await self.gzip_app(scope, receive, send)


app = FastAPI(
    title="Semiconductor YMS Agent Workbench",
    version="0.1.0",
    description="Wafer Map ONNX + VLM Vision Triage, Fisher Commonality Analysis & Read-Only DuckDB SQL Agent",
    lifespan=lifespan,
)

def resolve_cors_config(cfg: Any) -> dict[str, Any]:
    """Build safe CORS middleware config: never enable allow_credentials when wildcard '*' origin is active."""
    raw_origins = getattr(cfg, "cors_allow_origins", ("*",)) or ("*",)
    origins = [o.strip() for o in raw_origins if isinstance(o, str) and o.strip()] or ["*"]
    allow_credentials = bool(getattr(cfg, "cors_allow_credentials", False)) and ("*" not in origins)
    return {
        "allow_origins": origins,
        "allow_credentials": allow_credentials,
        "allow_methods": ["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
        "allow_headers": ["*"],
    }


app.add_middleware(CORSMiddleware, **resolve_cors_config(get_settings()))
app.add_middleware(_SSESafeGZipAndCacheMiddleware, minimum_size=500)


class AnalyzeRequest(BaseModel):
    wafer_id: Optional[str] = Field(default=None, max_length=128, description="Existing wafer_id in DuckDB")
    csv_text: Optional[str] = Field(default=None, description="Optional uploaded CSV wafer map (2D matrix or x,y,status)")
    lot_id: Optional[str] = Field(default=None, max_length=128, description="Optional lot_id override for CSV uploads")
    force_deep: bool = Field(default=False, description="Bypass 0-token normal fast pass")


class ReviewRequest(BaseModel):
    decision: Literal["confirmed", "rejected"]
    rejection_reason: Optional[str] = Field(default=None, max_length=200)
    reviewer_note: Optional[str] = Field(default=None, max_length=1000)


class FollowupTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class FollowupRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[FollowupTurn] = Field(default_factory=list, max_length=20)


class CaseRevokeRequest(BaseModel):
    reason: Optional[str] = Field(default="误操作或结论已过时", max_length=1000)


class SimInjectLotRequest(BaseModel):
    lot_id: str = Field(min_length=9, max_length=48)
    mode: Literal["single_root", "confounder", "subthreshold", "composite", "abstain", "normal"]
    pattern: str = Field(default="Edge-Ring", min_length=2, max_length=32)
    product_code: str = Field(default="N7_LOGIC_A", min_length=2, max_length=32)
    primary_root: Optional[list[str]] = None
    secondary_root: Optional[list[str]] = None
    confounder: Optional[list[str]] = None
    secondary_pattern: Optional[str] = None
    pm_note: str = ""
    rf_hours: float = 385.0
    seed: int = 20261228


_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="7" fill="#4f46e5"/>'
    '<circle cx="16" cy="16" r="10" fill="none" stroke="#a5b4fc" stroke-width="2"/>'
    '<circle cx="16" cy="16" r="4" fill="#34d399"/>'
    '</svg>'
)


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(content=_FAVICON_SVG, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


def _check_health_sync(cfg: Any) -> dict[str, Any]:
    ddb = YmsDuckDBStore.from_settings(cfg)
    sdb = YmsSqliteStore.from_settings(cfg)
    duckdb_ready = ddb.is_ready()
    sqlite_ready = sdb.is_ready()
    onnx_ready = False
    try:
        WaferOnnxClassifier.get_instance(cfg)
        onnx_ready = True
    except Exception:
        onnx_ready = False

    return {
        "status": "ok" if (duckdb_ready and sqlite_ready and onnx_ready) else "degraded",
        "duckdb_ready": duckdb_ready,
        "sqlite_ready": sqlite_ready,
        "onnx_ready": onnx_ready,
        "deepseek_configured": bool(cfg.deepseek_api_key),
        "vlm_configured": bool(cfg.vlm_api_key and cfg.vision_vlm_enabled),
        "vlm_model": cfg.vlm_model if cfg.vlm_api_key else None,
        "deepseek_model": cfg.deepseek_model,
    }


@app.get("/health")
async def health_check() -> dict[str, Any]:
    cfg = get_settings()
    return await asyncio.to_thread(_check_health_sync, cfg)


@app.get("/api/yms/settings")
async def get_yms_settings() -> dict[str, Any]:
    """Expose live non-secret YMS vision routing, commonality, and guardrail settings."""
    cfg = get_settings()
    return {
        "vision_vlm_enabled": bool(cfg.vision_vlm_enabled),
        "vlm_configured": bool(cfg.vlm_api_key and cfg.vision_vlm_enabled),
        "vlm_model": cfg.vlm_model,
        "deepseek_configured": bool(cfg.deepseek_api_key),
        "deepseek_model": cfg.deepseek_model,
        "vision_vlm_confidence_threshold": float(cfg.vision_vlm_confidence_threshold),
        "vision_vlm_margin_threshold": float(cfg.vision_vlm_margin_threshold),
        "normal_yield_fast_pass_threshold": float(cfg.normal_yield_fast_pass_threshold),
        "bh_fdr_alpha": 0.05,
        "max_daily_llm_calls": int(cfg.max_daily_llm_calls),
        "max_daily_vlm_calls": int(cfg.max_daily_vlm_calls),
        "max_agent_steps": int(cfg.max_agent_steps),
    }


def _duckdb_unavailable_http_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=503, detail=f"YMS 分析库（DuckDB）暂不可用：{exc}")


def _open_sqlite_store_sync(cfg: Any | None = None) -> YmsSqliteStore:
    """Resolve YmsSqliteStore inside a worker thread so _INIT_LOCK / file stat / schema init never blocks the event loop."""
    return YmsSqliteStore.from_settings() if cfg is None else YmsSqliteStore.from_settings(cfg)


@app.get("/api/yms/lots")
async def list_lots() -> dict[str, Any]:
    cfg = get_settings()
    ddb = YmsDuckDBStore.from_settings(cfg)

    def _query() -> list[dict[str, Any]]:
        sim_lots = list_sim_lots(cfg)
        base_lots = ddb.list_lots()
        return sim_lots + base_lots

    try:
        lots = await asyncio.to_thread(_query)
    except (FileNotFoundError, duckdb.Error) as exc:
        raise _duckdb_unavailable_http_error(exc) from exc
    return {"lots": lots}


@app.get("/api/yms/lots/{lot_id}/wafers")
async def list_lot_wafers(lot_id: str) -> dict[str, Any]:
    cfg = get_settings()
    ddb = get_sim_sandbox_store(cfg) if is_sim_lot_id(lot_id) else YmsDuckDBStore.from_settings(cfg)
    if ddb is None:
        raise HTTPException(status_code=404, detail=f"Lot '{lot_id}' not found.")
    try:
        wafers = await asyncio.to_thread(ddb.list_wafers, lot_id)
    except (FileNotFoundError, duckdb.Error) as exc:
        raise _duckdb_unavailable_http_error(exc) from exc
    if not wafers:
        raise HTTPException(status_code=404, detail=f"Lot '{lot_id}' not found.")
    return {"lot_id": lot_id, "wafers": wafers}


@app.get("/api/yms/wafers/{wafer_id}")
async def get_wafer_detail(wafer_id: str) -> dict[str, Any]:
    cfg = get_settings()
    ddb = get_sim_sandbox_store(cfg) if is_sim_wafer_id(wafer_id) else YmsDuckDBStore.from_settings(cfg)
    if ddb is None:
        raise HTTPException(status_code=404, detail=f"Wafer '{wafer_id}' not found.")
    try:
        rec = await asyncio.to_thread(ddb.get_wafer_detail_with_routing, wafer_id)
    except (FileNotFoundError, duckdb.Error) as exc:
        raise _duckdb_unavailable_http_error(exc) from exc
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Wafer '{wafer_id}' not found.")
    return rec


@app.post("/api/yms/sim/inject")
async def inject_simulated_yms_lot(req: SimInjectLotRequest) -> dict[str, Any]:
    cfg = get_settings()
    try:
        return await asyncio.to_thread(
            inject_sim_lot,
            lot_id=req.lot_id,
            mode=req.mode,
            pattern=req.pattern,
            product_code=req.product_code,
            primary_root=req.primary_root,
            secondary_root=req.secondary_root,
            confounder=req.confounder,
            secondary_pattern=req.secondary_pattern,
            pm_note=req.pm_note,
            rf_hours=req.rf_hours,
            seed=req.seed,
            cfg=cfg,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/api/yms/sim/reset")
async def reset_simulated_yms_lots() -> dict[str, Any]:
    cfg = get_settings()
    return await asyncio.to_thread(reset_sim_sandbox, cfg)


_MAX_ANALYZE_STREAM_BODY_BYTES = 3 * 1024 * 1024
_MAX_CONCURRENT_YMS_SSE_STREAMS = 16
_YMS_SSE_SEMAPHORES: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakKeyDictionary()


def _get_yms_sse_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _YMS_SSE_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(_MAX_CONCURRENT_YMS_SSE_STREAMS)
        _YMS_SSE_SEMAPHORES[loop] = sem
    return sem


async def _make_yms_stream_generator(
    *,
    wafer_map: np.ndarray,
    wafer_id: str,
    lot_id: str,
    force_deep: bool,
    include_wafer_snapshot: bool,
    settings: Any,
    duckdb_store: YmsDuckDBStore,
    sqlite_store: YmsSqliteStore,
    sse_semaphore: asyncio.Semaphore,
):
    """Module-level SSE generator so analyze_wafer_stream never pins raw request/csv_text in closure."""
    acquired = False
    try:
        try:
            await asyncio.wait_for(sse_semaphore.acquire(), timeout=1.5)
            acquired = True
        except asyncio.TimeoutError:
            err_payload = json.dumps(
                {"error": "当前 YMS 流式分析并发已达上限，请稍后重试。"},
                ensure_ascii=False,
                allow_nan=False,
            )
            yield f"event: error\ndata: {err_payload}\n\n"
            return

        async for evt in stream_yms_analysis(
            wafer_map=wafer_map,
            wafer_id=wafer_id,
            lot_id=lot_id,
            force_deep=force_deep,
            include_wafer_snapshot=include_wafer_snapshot,
            settings=settings,
            duckdb_store=duckdb_store,
            sqlite_store=sqlite_store,
        ):
            event_name = evt["event"]
            payload = json.dumps(
                sanitize_json_value(evt["data"]),
                ensure_ascii=False,
                allow_nan=False,
            )
            yield f"event: {event_name}\ndata: {payload}\n\n"
    except Exception as exc:
        err_payload = json.dumps({"error": str(exc)}, ensure_ascii=False, allow_nan=False)
        yield f"event: error\ndata: {err_payload}\n\n"
    finally:
        if acquired:
            sse_semaphore.release()


@app.post("/api/yms/analyses/stream")
async def analyze_wafer_stream(request: Request) -> StreamingResponse:
    cfg = get_settings()
    _assert_same_origin_for_mutation(request, cfg)
    sse_sem = _get_yms_sse_semaphore()
    if sse_sem.locked():
        raise HTTPException(
            status_code=503,
            detail="当前 YMS 流式分析并发已达上限，请稍后重试。",
        )
    raw_body = await _read_bounded_body(
        request,
        _MAX_ANALYZE_STREAM_BODY_BYTES,
        label="/api/yms/analyses/stream",
    )
    try:
        raw_text = raw_body.decode("utf-8") if raw_body else ""
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="Invalid JSON request body.") from exc
    if raw_text and exceeds_json_nesting_depth(raw_text, max_depth=64):
        raise HTTPException(status_code=422, detail="JSON request body exceeds maximum nesting depth.")
    try:
        payload = json.loads(raw_text) if raw_text else {}
    except (json.JSONDecodeError, RecursionError) as exc:
        raise HTTPException(status_code=422, detail="Invalid JSON request body.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Request body must be a JSON object.")
    try:
        req = AnalyzeRequest.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc

    use_sim_store = is_sim_wafer_id(req.wafer_id) or is_sim_lot_id(req.lot_id)
    ddb = (get_sim_sandbox_store(cfg) if use_sim_store else None) or YmsDuckDBStore.from_settings(cfg)

    force_deep = bool(req.force_deep)
    is_custom_upload = bool(req.csv_text)
    wafer_id_clean = (req.wafer_id or "").strip()
    if req.csv_text:
        if len(req.csv_text.encode("utf-8")) > 2 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="CSV file exceeds 2MB limit.")
        try:
            wafer_map = await asyncio.to_thread(parse_wafer_csv, req.csv_text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        wafer_id = wafer_id_clean or "CUSTOM-WAFER"
        lot_id = normalize_lot_id(req.lot_id, default=CUSTOM_UPLOAD_LOT_ID)
    elif wafer_id_clean:
        try:
            rec = await asyncio.to_thread(ddb.get_wafer_record, wafer_id_clean)
        except (FileNotFoundError, duckdb.Error) as exc:
            raise _duckdb_unavailable_http_error(exc) from exc
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Wafer '{wafer_id_clean}' not found.")
        try:
            wafer_map = np.asarray(rec["wafer_map"], dtype=np.uint8)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="Wafer map data is corrupted or invalid.") from exc
        wafer_id = rec["wafer_id"]
        lot_id = rec["lot_id"]
    else:
        raise HTTPException(status_code=400, detail="Either 'wafer_id' or 'csv_text' must be provided.")

    if wafer_map.ndim != 2 or wafer_map.size == 0 or not bool(np.any(wafer_map > 0)):
        raise HTTPException(
            status_code=422,
            detail="晶圆图不含有效 Die（全为 0 或矩阵为空），请检查上传的 CSV 数据。",
        )

    sdb = await asyncio.to_thread(_open_sqlite_store_sync, cfg)
    del raw_body, raw_text, payload, req
    return StreamingResponse(
        _make_yms_stream_generator(
            wafer_map=wafer_map,
            wafer_id=wafer_id,
            lot_id=lot_id,
            force_deep=force_deep,
            include_wafer_snapshot=is_custom_upload,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
            sse_semaphore=sse_sem,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/yms/analyses")
async def list_analyses(
    limit: int = Query(default=20, ge=1, le=50),
    status: str = "all",
) -> dict[str, Any]:
    filter_status = status if status in {"pending_review", "confirmed", "rejected", "fast_pass"} else None

    def _run() -> dict[str, Any]:
        return _open_sqlite_store_sync().list_analyses_with_summary(limit=limit, status=filter_status)

    return await asyncio.to_thread(_run)


@app.get("/api/yms/analyses/bad-cases.jsonl", response_class=PlainTextResponse)
async def export_rejected_bad_cases() -> PlainTextResponse:
    def _run() -> str:
        bad_cases = _open_sqlite_store_sync().list_rejected_bad_cases(limit=200)
        lines = [
            json.dumps(sanitize_json_value(item), ensure_ascii=False, allow_nan=False)
            for item in bad_cases
        ]
        return "\n".join(lines) + ("\n" if lines else "")

    content = await asyncio.to_thread(_run)
    return PlainTextResponse(
        content=content,
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="yms_rejected_bad_cases.jsonl"'},
    )


@app.get("/api/yms/analyses/bad-cases/replay")
async def preview_rejected_bad_cases_replay(
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    """Deterministically replay rejected bad cases against current ONNX, commonality, and pitfall RAG."""
    cfg = get_settings()
    ddb = YmsDuckDBStore.from_settings(cfg)

    def _run() -> dict[str, Any]:
        sdb = _open_sqlite_store_sync(cfg)
        return run_bad_case_replay(sdb, ddb, cfg, limit=limit)

    return await asyncio.to_thread(_run)


@app.get("/api/yms/analyses/{analysis_id}")
async def get_analysis(analysis_id: str) -> dict[str, Any]:
    def _run() -> dict[str, Any] | None:
        return _open_sqlite_store_sync().get_analysis(analysis_id)

    rec = await asyncio.to_thread(_run)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    return rec


@app.post("/api/yms/analyses/{analysis_id}/review")
async def review_analysis(analysis_id: str, req: ReviewRequest, request: Request) -> dict[str, Any]:
    cfg = get_settings()
    _assert_same_origin_for_mutation(request, cfg)

    def _run() -> dict[str, Any]:
        return _open_sqlite_store_sync(cfg).submit_review(
            analysis_id=analysis_id,
            decision=req.decision,
            rejection_reason=req.rejection_reason,
            reviewer_note=req.reviewer_note,
        )

    try:
        return await asyncio.to_thread(_run)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ReviewStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/yms/analyses/{analysis_id}/report.md", response_class=PlainTextResponse)
async def export_8d_report(analysis_id: str) -> PlainTextResponse:
    def _run() -> str | None:
        rec = _open_sqlite_store_sync().get_analysis(analysis_id)
        if rec is None:
            return None
        return render_8d_markdown(rec)

    md = await asyncio.to_thread(_run)
    if md is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", analysis_id) or "analysis"
    return PlainTextResponse(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_id}_8D_report.md"'},
    )


@app.get("/api/yms/cases")
async def list_cases(
    status: str = "all",
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    allowed = status if status in {"active", "revoked", "all"} else "all"

    def _run() -> dict[str, Any]:
        return _open_sqlite_store_sync().list_cases_with_counts(limit=limit, status=allowed)

    return await asyncio.to_thread(_run)


@app.post("/api/yms/cases/{case_id}/revoke")
async def revoke_yms_case(case_id: str, req: CaseRevokeRequest, request: Request) -> dict[str, Any]:
    cfg = get_settings()
    _assert_same_origin_for_mutation(request, cfg)

    def _run() -> dict[str, Any]:
        return _open_sqlite_store_sync(cfg).revoke_verified_case(
            case_id,
            reason=req.reason or "误操作或结论已过时",
        )

    try:
        updated = await asyncio.to_thread(_run)
        return {"case": updated}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/yms/cases/{case_id}/restore")
async def restore_yms_case(case_id: str, request: Request) -> dict[str, Any]:
    cfg = get_settings()
    _assert_same_origin_for_mutation(request, cfg)

    def _run() -> dict[str, Any]:
        return _open_sqlite_store_sync(cfg).restore_verified_case(case_id)

    try:
        updated = await asyncio.to_thread(_run)
        return {"case": updated}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ReviewStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/yms/knowledge/search")
async def yms_knowledge_search(
    q: str = Query(default="", max_length=500),
    defect_type: str = Query(default="", max_length=100),
    top_k: int = Query(default=6, ge=1, le=12),
) -> dict[str, Any]:
    if not q.strip() and not defect_type.strip():
        docs = [
            {
                "evidence_id": d["doc_id"],
                "source": "yms_process_kb",
                "defect_type": d["defect_type"],
                "title": d["title"],
                "mechanism": d["mechanism"],
                "wat_signature": d["wat_signature"],
                "recommended_actions": d["recommended_actions"],
                "score": 1.0,
            }
            for d in YMS_KNOWLEDGE_DOCS[: min(top_k, 12)]
        ]
        return {"results": docs}

    def _run() -> list[dict[str, Any]]:
        sdb = _open_sqlite_store_sync()
        return search_knowledge_and_cases(
            query=q.strip() or defect_type.strip(),
            defect_type=defect_type.strip(),
            sqlite_store=sdb,
            top_k=min(top_k, 12),
        )

    hits = await asyncio.to_thread(_run)
    return {"results": hits}


@app.get("/api/hub/fdc/cases")
async def hub_fdc_cases() -> dict[str, Any]:
    cfg = get_settings()

    async def _fetch_active_cases() -> tuple[list[dict[str, Any]], bool, str | None]:
        out: list[dict[str, Any]] = []
        try:
            async with borrow_async_client(timeout=httpx.Timeout(10.0, connect=3.0)) as client:
                resp = await client.get(f"{cfg.fdc_base_url.rstrip('/')}/api/knowledge/chunks")
                if resp.status_code != 200:
                    return [], False, f"FDC 服务返回 HTTP {resp.status_code}"
                try:
                    chunks = resp.json()
                except Exception:
                    return [], False, "FDC 服务返回的案例列表非合法 JSON"
                if not isinstance(chunks, list):
                    return [], False, "FDC 服务返回的案例列表格式异常"
                for ch in chunks:
                    if not isinstance(ch, dict):
                        continue
                    cid = str(ch.get("chunk_id") or "")
                    if cid.startswith("case-"):
                        body = str(ch.get("text") or ch.get("body") or "")
                        out.append(
                            {
                                "chunk_id": cid,
                                "title": str(ch.get("title") or cid),
                                "subsystem": str(ch.get("subsystem") or "vacuum_pressure"),
                                "body": body,
                                "text": body,
                                "status": "active",
                            }
                        )
                return out, True, None
        except Exception as exc:
            return [], False, f"FDC 服务不可达（{type(exc).__name__}）"

    def _fetch_revoked_cases() -> list[dict[str, Any]]:
        return _open_sqlite_store_sync(cfg).list_revoked_fdc_cases(limit=50)

    (active_cases, fdc_connected, fdc_error), revoked_cases = await asyncio.gather(
        _fetch_active_cases(),
        asyncio.to_thread(_fetch_revoked_cases),
    )
    return {
        "active": active_cases,
        "revoked": revoked_cases,
        "active_count": len(active_cases),
        "revoked_count": len(revoked_cases),
        "fdc_connected": fdc_connected,
        "fdc_error": fdc_error,
    }


_CASE_CHUNK_ID_RE = re.compile(r"^case-[A-Za-z0-9_-]{1,80}$")
_FDC_CASE_MUTATION_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = WeakKeyDictionary()


def _get_fdc_case_mutation_lock(chunk_id: str) -> asyncio.Lock:
    """Return a loop-scoped, memory-bounded asyncio.Lock per FDC chunk_id to serialize revoke/restore."""
    loop = asyncio.get_running_loop()
    per_loop = _FDC_CASE_MUTATION_LOCKS.get(loop)
    if per_loop is None:
        per_loop = {}
        _FDC_CASE_MUTATION_LOCKS[loop] = per_loop
    lock = per_loop.get(chunk_id)
    if lock is None:
        if len(per_loop) >= 256:
            idle_keys = [k for k, lk in per_loop.items() if not lk.locked()]
            for k in idle_keys[:128]:
                per_loop.pop(k, None)
        lock = asyncio.Lock()
        per_loop[chunk_id] = lock
    return lock


def _normalize_origin_host_port(host_value: str, scheme: str) -> str:
    raw = (host_value or "").strip()
    if not raw or any(ch in raw for ch in ("/", "\\", "@", " ", "\t", "\r", "\n")):
        return ""
    scheme_norm = (scheme or "http").strip().lower()
    try:
        parsed = urlparse(f"{scheme_norm}://{raw}")
        hostname = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        return ""
    if not hostname:
        return ""
    default_port = 443 if scheme_norm == "https" else 80
    eff_port = port if port is not None else default_port
    host_fmt = f"[{hostname}]" if ":" in hostname else hostname
    return f"{host_fmt}:{eff_port}"


def _assert_same_origin_for_mutation(request: Request, cfg: Any) -> None:
    """Prevent untrusted cross-origin browser pages from triggering state-mutating or quota-consuming routes."""
    raw_origin = request.headers.get("origin")
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()

    explicit_origins: set[str] = set()
    for item in (getattr(cfg, "cors_allow_origins", ()) or ()):
        if not isinstance(item, str):
            continue
        cleaned = item.strip().rstrip("/")
        if not cleaned or cleaned == "*":
            continue
        p = urlparse(cleaned)
        if (
            p.scheme.lower() in ("http", "https")
            and p.netloc
            and not p.path
            and not p.query
            and not p.fragment
            and p.username is None
            and p.password is None
        ):
            norm_hp = _normalize_origin_host_port(p.netloc, p.scheme)
            if norm_hp:
                explicit_origins.add(f"{p.scheme.lower()}://{norm_hp}")

    if raw_origin is None:
        if sec_fetch_site == "cross-site":
            raise HTTPException(
                status_code=403,
                detail="禁止跨站调用受保护的状态变更接口（缺少可信同源 Origin）。",
            )
        return

    origin = raw_origin.strip().rstrip("/")
    if not origin or origin.lower() == "null":
        raise HTTPException(
            status_code=403,
            detail="禁止来自匿名或非法 Origin 的受保护状态变更请求。",
        )
    parsed_origin = urlparse(origin)
    origin_scheme = parsed_origin.scheme.lower()
    if (
        origin_scheme not in ("http", "https")
        or not parsed_origin.netloc
        or parsed_origin.path
        or parsed_origin.query
        or parsed_origin.fragment
        or parsed_origin.username is not None
        or parsed_origin.password is not None
    ):
        raise HTTPException(
            status_code=403,
            detail="禁止来自非法 Origin 的受保护状态变更请求。",
        )
    origin_hp = _normalize_origin_host_port(parsed_origin.netloc, origin_scheme)
    if not origin_hp:
        raise HTTPException(
            status_code=403,
            detail="禁止来自非法 Origin 的受保护状态变更请求。",
        )
    if f"{origin_scheme}://{origin_hp}" in explicit_origins:
        return

    req_host = (request.headers.get("host") or request.url.netloc or "").strip()
    req_proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "http").split(",")[0].strip().lower()
    if req_proto not in ("http", "https"):
        req_proto = "http"
    req_hp = _normalize_origin_host_port(req_host, req_proto)
    req_hp_origin_scheme = _normalize_origin_host_port(req_host, origin_scheme)
    if req_host and (
        (req_hp and origin_hp == req_hp and origin_scheme == req_proto)
        or (
            req_hp_origin_scheme
            and origin_hp == req_hp_origin_scheme
            and req_proto == "http"
            and origin_scheme == "https"
            and parsed_origin.port is None
            and ":" not in req_host
        )
    ):
        return

    raise HTTPException(
        status_code=403,
        detail="禁止跨源调用受保护的状态变更接口，请通过同源工作台或在 CORS_ALLOW_ORIGINS 显式配置可信来源。",
    )


_assert_same_origin_for_admin_mutation = _assert_same_origin_for_mutation


async def _probe_fdc_chunk_presence(
    client: Any,
    base: str,
    chunk_id: str,
) -> Literal["present", "absent", "unknown"]:
    """Re-query upstream FDC chunks after an ambiguous DELETE failure to verify whether chunk_id still exists."""
    try:
        resp = await client.get(f"{base}/api/knowledge/chunks")
        if resp.status_code != 200:
            return "unknown"
        chunks = resp.json()
        if not isinstance(chunks, list):
            return "unknown"
        exists = any(isinstance(c, dict) and str(c.get("chunk_id")) == chunk_id for c in chunks)
        return "present" if exists else "absent"
    except Exception:
        return "unknown"


@app.post("/api/hub/fdc/cases/{chunk_id}/revoke")
async def hub_fdc_revoke_case(chunk_id: str, req: CaseRevokeRequest, request: Request) -> dict[str, Any]:
    cfg = get_settings()
    _assert_same_origin_for_admin_mutation(request, cfg)
    if not _CASE_CHUNK_ID_RE.fullmatch(chunk_id):
        raise HTTPException(status_code=400, detail="仅允许作废格式合法的沉淀案例（case-*），不允许删除内置设备手册。")
    sdb = await asyncio.to_thread(_open_sqlite_store_sync, cfg)
    base = cfg.fdc_base_url.rstrip("/")
    async with _get_fdc_case_mutation_lock(chunk_id):
        try:
            async with borrow_async_client(timeout=httpx.Timeout(25.0, connect=3.0)) as client:
                list_resp = await client.get(f"{base}/api/knowledge/chunks")
                if list_resp.status_code != 200:
                    raise HTTPException(status_code=502, detail="无法从 FDC 服务读取案例内容。")
                try:
                    raw_chunks = list_resp.json()
                except Exception as exc:
                    raise HTTPException(status_code=502, detail="FDC 服务返回的案例列表非合法 JSON。") from exc
                if not isinstance(raw_chunks, list):
                    raise HTTPException(status_code=502, detail="FDC 服务返回的案例列表格式异常。")
                target = next(
                    (c for c in raw_chunks if isinstance(c, dict) and str(c.get("chunk_id")) == chunk_id),
                    None,
                )
                if target is None:
                    raise HTTPException(status_code=404, detail=f"未找到 FDC 案例 {chunk_id}。")

                body = str(target.get("text") or target.get("body") or "")
                # Write-ahead archive BEFORE upstream delete so local SQLite errors never cause irreversible FDC case loss.
                try:
                    prev_archived = await asyncio.to_thread(sdb.get_archived_fdc_case, chunk_id)
                    archived = await asyncio.to_thread(
                        sdb.archive_fdc_case,
                        chunk_id=chunk_id,
                        title=str(target.get("title") or chunk_id),
                        subsystem=str(target.get("subsystem") or "vacuum_pressure"),
                        body=body,
                        reason=req.reason or "误操作或结论已过时",
                    )
                except Exception as exc:
                    raise HTTPException(
                        status_code=500,
                        detail=f"本地归档快照写入失败，已中止 FDC 索引摘除以防案例丢失：{exc}",
                    ) from exc

                del_headers = {"X-API-Key": cfg.fdc_admin_api_key} if cfg.fdc_admin_api_key else {}
                try:
                    del_resp = await client.delete(f"{base}/api/knowledge/chunks/{chunk_id}", headers=del_headers)
                except (
                    httpx.ConnectError,
                    httpx.ConnectTimeout,
                    httpx.UnsupportedProtocol,
                    httpx.InvalidURL,
                ) as exc:
                    # Request never reached upstream: safe to roll back write-ahead archive.
                    try:
                        await asyncio.to_thread(sdb.rollback_fdc_case_archive, chunk_id, prev_archived)
                    except Exception:
                        pass
                    raise HTTPException(status_code=502, detail=f"FDC 案例作废失败：{exc}") from exc
                except Exception as exc:
                    # Ambiguous transport failure (e.g. ReadTimeout / RemoteProtocolError): upstream may have deleted it.
                    reconcile_state = await _probe_fdc_chunk_presence(client, base, chunk_id)
                    if reconcile_state == "present":
                        try:
                            await asyncio.to_thread(sdb.rollback_fdc_case_archive, chunk_id, prev_archived)
                        except Exception:
                            pass
                        raise HTTPException(status_code=502, detail=f"FDC 案例作废失败：{exc}") from exc
                    if reconcile_state == "absent":
                        return {"case": archived}
                    raise HTTPException(
                        status_code=502,
                        detail=(
                            f"FDC 案例作废结果未知（上游通信中断：{type(exc).__name__}），"
                            "为防止案例永久丢失已保留本地归档快照，请刷新核对或按需恢复。"
                        ),
                    ) from exc

                if del_resp.status_code not in (200, 204):
                    err_status = del_resp.status_code if 400 <= del_resp.status_code < 600 else 502
                    if 500 <= del_resp.status_code < 600:
                        reconcile_state = await _probe_fdc_chunk_presence(client, base, chunk_id)
                        if reconcile_state == "absent":
                            return {"case": archived}
                        if reconcile_state == "unknown":
                            raise HTTPException(
                                status_code=err_status,
                                detail=(
                                    f"FDC 索引摘除返回 HTTP {del_resp.status_code} 且核验不可达，"
                                    "为防止案例永久丢失已保留本地归档快照，请刷新核对或按需恢复。"
                                ),
                            )
                    try:
                        await asyncio.to_thread(sdb.rollback_fdc_case_archive, chunk_id, prev_archived)
                    except Exception:
                        pass
                    raise HTTPException(
                        status_code=err_status,
                        detail=f"FDC 索引摘除失败：{del_resp.text[:200]}",
                    )
                return {"case": archived}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"FDC 案例作废失败：{exc}") from exc


@app.post("/api/hub/fdc/cases/{chunk_id}/restore")
async def hub_fdc_restore_case(chunk_id: str, request: Request) -> dict[str, Any]:
    cfg = get_settings()
    _assert_same_origin_for_admin_mutation(request, cfg)
    if not _CASE_CHUNK_ID_RE.fullmatch(chunk_id):
        raise HTTPException(status_code=400, detail="案例编号格式非法。")
    sdb = await asyncio.to_thread(_open_sqlite_store_sync, cfg)
    base = cfg.fdc_base_url.rstrip("/")
    async with _get_fdc_case_mutation_lock(chunk_id):
        archived = await asyncio.to_thread(sdb.get_archived_fdc_case, chunk_id)
        if archived is None:
            raise HTTPException(status_code=404, detail=f"归档库中未找到 FDC 案例 {chunk_id}。")
        if str(archived.get("status") or "").strip() != "revoked":
            raise HTTPException(status_code=409, detail=f"FDC 案例 {chunk_id} 当前已处于生效状态，无需重复恢复。")
        async def _mark_restored_local() -> None:
            try:
                await asyncio.to_thread(sdb.mark_fdc_case_restored, chunk_id)
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"FDC 上游已恢复写入，但本地归档状态同步失败：{exc}",
                ) from exc

        try:
            async with borrow_async_client(timeout=httpx.Timeout(30.0, connect=3.0)) as client:
                post_headers = {"X-API-Key": cfg.fdc_admin_api_key} if cfg.fdc_admin_api_key else {}
                try:
                    resp = await client.post(
                        f"{base}/api/knowledge/chunks",
                        headers=post_headers,
                        json={
                            "chunk_id": archived["chunk_id"],
                            "title": archived["title"],
                            "subsystem": archived["subsystem"] or "vacuum_pressure",
                            "body": archived["body"],
                        },
                    )
                except (
                    httpx.ConnectError,
                    httpx.ConnectTimeout,
                    httpx.UnsupportedProtocol,
                    httpx.InvalidURL,
                ) as exc:
                    raise HTTPException(status_code=502, detail=f"FDC 案例恢复失败：{exc}") from exc
                except Exception as exc:
                    # Ambiguous transport failure (e.g. ReadTimeout / RemoteProtocolError): upstream may have created it.
                    reconcile_state = await _probe_fdc_chunk_presence(client, base, chunk_id)
                    if reconcile_state == "present":
                        await _mark_restored_local()
                        return {"restored": chunk_id, "status": "active", "reconciled": True}
                    if reconcile_state == "absent":
                        raise HTTPException(status_code=502, detail=f"FDC 案例恢复失败：{exc}") from exc
                    raise HTTPException(
                        status_code=502,
                        detail=(
                            f"FDC 案例恢复结果未知（上游通信中断：{type(exc).__name__}），"
                            "已保留本地归档快照，请刷新核对后按需重试。"
                        ),
                    ) from exc

                if resp.status_code not in (200, 201):
                    err_status = resp.status_code if 400 <= resp.status_code < 600 else 502
                    if resp.status_code == 409 or 500 <= resp.status_code < 600:
                        reconcile_state = await _probe_fdc_chunk_presence(client, base, chunk_id)
                        if reconcile_state == "present":
                            await _mark_restored_local()
                            return {"restored": chunk_id, "status": "active", "reconciled": True}
                        if reconcile_state == "unknown" and 500 <= resp.status_code < 600:
                            raise HTTPException(
                                status_code=err_status,
                                detail=(
                                    f"FDC 案例恢复写入返回 HTTP {resp.status_code} 且核验不可达，"
                                    "已保留本地归档快照，请刷新核对后按需重试。"
                                ),
                            )
                    raise HTTPException(
                        status_code=err_status,
                        detail=f"FDC 案例恢复写入失败：{resp.text[:200]}",
                    )
            await _mark_restored_local()
            return {"restored": chunk_id, "status": "active"}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"FDC 案例恢复失败：{exc}") from exc


@app.get("/api/hub/agents")
async def hub_agents() -> dict[str, Any]:
    return await get_hub_agents_status()


@app.get("/api/hub/fdc/diagnostics")
async def hub_fdc_diagnostics(
    step_id: str = Query(..., max_length=128),
    tool_id: str = Query(..., max_length=128),
    chamber_id: str = Query(default="", max_length=128),
) -> dict[str, Any]:
    return await query_fdc_equipment_async(step_id=step_id, tool_id=tool_id, chamber_id=chamber_id)


def _compact_tool_result(result: dict[str, Any], row_limit: int = 8) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in result.items():
        if k in {"sparklines", "feature_vector"}:
            continue
        if k in {"rows", "recent_records", "matches", "alarms", "top_sensors", "root_cause_sensors", "downstream_sensors"} and isinstance(v, list):
            out[k] = v[:row_limit]
        elif k == "documents" and isinstance(v, list):
            out[k] = compact_documents_for_llm(
                v,
                max_positive=3,
                max_pitfalls=2,
                max_mechanism_chars=220,
            )
        elif k == "related_cases" and isinstance(v, list):
            case_limit = min(3, max(1, row_limit))
            body_limit = 220 if row_limit >= 3 else 120
            compact_cases: list[dict[str, Any]] = []
            for item in v:
                if not isinstance(item, dict):
                    continue
                entry: dict[str, Any] = {}
                for ck in ("chunk_id", "title", "subsystem", "score"):
                    if item.get(ck) is not None and item.get(ck) != "":
                        entry[ck] = item[ck]
                body_raw = item.get("body") if item.get("body") is not None else item.get("text")
                if body_raw is not None:
                    body_str = str(body_raw).strip()
                    if body_str:
                        entry["body"] = body_str[:body_limit]
                if entry:
                    compact_cases.append(entry)
                if len(compact_cases) >= case_limit:
                    break
            out[k] = compact_cases
        else:
            out[k] = v
    return out


def _build_followup_context(rec: dict[str, Any], max_chars: int = 6000) -> str:
    """Build a structured, lossless report + tool-trace context for multi-turn follow-up Q&A."""
    rep = rec.get("report") or {}
    trace = rec.get("trace") or []

    onnx_summary: dict[str, Any] | None = None
    vlm_summary: dict[str, Any] | None = None
    commonality_summary: dict[str, Any] | None = None
    wafer_routing_rows: list[dict[str, Any]] = []
    pitfall_warnings: list[dict[str, Any]] = []
    fallback_knowledge_docs: list[dict[str, Any]] = []
    tool_evidences: list[dict[str, Any]] = []

    for item in trace:
        if not isinstance(item, dict):
            continue
        node = item.get("node")
        data = item.get("data")
        if not isinstance(data, dict):
            continue
        if node == "ingest_and_classify":
            onnx_summary = {
                "evidence_id": data.get("evidence_id", "ONNX-01"),
                "top1_label": data.get("top1_label"),
                "top1_prob": data.get("top1_prob"),
                "top2_label": data.get("top2_label"),
                "top2_prob": data.get("top2_prob"),
                "feature_summary": data.get("feature_summary"),
            }
        elif node == "vlm_review":
            vlm_summary = {
                "evidence_id": data.get("evidence_id", "VLM-01"),
                "route": data.get("route"),
                "final_label": data.get("final_label"),
                "secondary_label": data.get("secondary_label"),
                "is_composite": data.get("is_composite"),
                "visual_observation": data.get("visual_observation"),
            }
        elif node == "commonality_engine":
            commonality_summary = {
                "total_wafers": data.get("total_wafers"),
                "abnormal_wafers": data.get("abnormal_wafers"),
                "normal_wafers": data.get("normal_wafers"),
                "fdr_method": data.get("fdr_method"),
                "composite_unmasked": bool(data.get("composite_unmasked", False)),
                "suspects": [
                    dict(s) for s in (data.get("suspects") or [])[:4] if isinstance(s, dict)
                ],
            }
        elif node == "wafer_routing":
            raw_routing = data.get("routing")
            if isinstance(raw_routing, list):
                wafer_routing_rows = [
                    {
                        "step_seq": r.get("step_seq"),
                        "step_id": r.get("step_id"),
                        "tool_id": r.get("tool_id"),
                        "chamber_id": r.get("chamber_id"),
                        "recipe_id": r.get("recipe_id"),
                    }
                    for r in raw_routing
                    if isinstance(r, dict)
                ][:12]
        elif node == "pitfall_guard":
            raw_pitfalls = data.get("pitfalls")
            if isinstance(raw_pitfalls, list):
                pitfall_warnings = [p for p in raw_pitfalls if isinstance(p, dict)][:2]
        elif node == "fallback_knowledge":
            raw_docs = data.get("documents")
            if isinstance(raw_docs, list):
                fallback_knowledge_docs = compact_documents_for_llm(
                    raw_docs,
                    max_positive=3,
                    max_pitfalls=0,
                    max_mechanism_chars=220,
                )
        elif node == "tool_call":
            res = data.get("result")
            tool_evidences.append(
                {
                    "tool": data.get("tool"),
                    "arguments": data.get("arguments"),
                    "result": _compact_tool_result(res, row_limit=8) if isinstance(res, dict) else res,
                }
            )

    if wafer_routing_rows and commonality_summary and isinstance(commonality_summary.get("suspects"), list):
        visited_set = {
            (
                str(r.get("step_id") or "").strip(),
                str(r.get("tool_id") or "").strip(),
                str(r.get("chamber_id") or "").strip(),
            )
            for r in wafer_routing_rows
            if r.get("step_id") and r.get("tool_id") and r.get("chamber_id")
        }
        if visited_set:
            for s in commonality_summary["suspects"]:
                ent = (
                    str(s.get("step_id") or "").strip(),
                    str(s.get("tool_id") or "").strip(),
                    str(s.get("chamber_id") or "").strip(),
                )
                s["wafer_visited"] = ent in visited_set

    evidence_trace: dict[str, Any] = {
        "onnx": onnx_summary,
        "vlm": vlm_summary,
        "commonality": commonality_summary,
        "tool_evidences": tool_evidences,
    }
    if wafer_routing_rows:
        evidence_trace["wafer_routing"] = wafer_routing_rows
    if pitfall_warnings:
        evidence_trace["rejected_pitfalls"] = pitfall_warnings
    if fallback_knowledge_docs:
        evidence_trace["fallback_knowledge"] = fallback_knowledge_docs

    ctx: dict[str, Any] = {
        "meta": {
            "analysis_id": rec.get("analysis_id"),
            "wafer_id": rec.get("wafer_id"),
            "lot_id": rec.get("lot_id"),
            "yield_pct": rec.get("yield_pct"),
            "vision_route": rec.get("vision_route"),
            "final_pattern": rec.get("final_pattern"),
            "status": rec.get("status"),
        },
        "report": rep,
        "evidence_trace": evidence_trace,
    }

    serialized = json.dumps(sanitize_json_value(ctx), ensure_ascii=False, allow_nan=False)
    if len(serialized) <= max_chars:
        return serialized

    # Progressive compaction on trace rows while preserving full report & eight_d_draft
    for row_lim in (3, 1):
        compact_tools = []
        for te in tool_evidences:
            res = te.get("result")
            compact_tools.append(
                {
                    "tool": te.get("tool"),
                    "arguments": te.get("arguments"),
                    "result": _compact_tool_result(res, row_limit=row_lim) if isinstance(res, dict) else res,
                }
            )
        ctx["evidence_trace"]["tool_evidences"] = compact_tools
        serialized = json.dumps(sanitize_json_value(ctx), ensure_ascii=False, allow_nan=False)
        if len(serialized) <= max_chars:
            return serialized

    if len(ctx["evidence_trace"]["tool_evidences"]) > 4:
        ctx["evidence_trace"]["tool_evidences"] = ctx["evidence_trace"]["tool_evidences"][-4:]
        ctx["evidence_trace"]["tool_evidences_truncated"] = True
        serialized = json.dumps(sanitize_json_value(ctx), ensure_ascii=False, allow_nan=False)
    return serialized


def _build_offline_followup_answer(rec: dict[str, Any], prefix: str) -> str:
    rep = rec.get("report") or {}
    hyps = rep.get("root_cause_hypotheses") or []
    top_h = hyps[0] if isinstance(hyps, list) and hyps and isinstance(hyps[0], dict) else {}
    target_str = ""
    if top_h.get("step_id") or top_h.get("tool_id"):
        target_str = f"首要嫌疑机台 {top_h.get('step_id', '')}/{top_h.get('tool_id', '')}/{top_h.get('chamber_id', '')}；"
    d5 = (rep.get("eight_d_draft") or {}).get("d5_corrective_actions") or []
    d5_str = "；".join(str(x) for x in d5[:2]) if isinstance(d5, list) and d5 else "核查 D5 纠正措施与嫌疑腔室 PM 记录"
    return (
        f"[{prefix}] 当前晶圆 {rec['wafer_id']} 缺陷模式为 {rep.get('defect_pattern')}，"
        f"核心结论：{rep.get('executive_summary')}。{target_str}建议措施：{d5_str}。"
    )


def _normalize_followup_turns(history: list[FollowupTurn], question: str) -> list[dict[str, str]]:
    """Keep follow-up turns strictly alternating (dropping orphan leading assistant turns and merging adjacent same-role turns)."""
    normalized: list[dict[str, str]] = []
    for turn in history[-10:]:
        content = turn.content.strip()
        if not content:
            continue
        if not normalized and turn.role == "assistant":
            continue
        if normalized and normalized[-1]["role"] == turn.role:
            normalized[-1]["content"] = f"{normalized[-1]['content']}\n{content}"
        else:
            normalized.append({"role": turn.role, "content": content})
    if normalized and normalized[-1]["role"] == "user":
        normalized[-1]["content"] = f"{normalized[-1]['content']}\n{question}"
    else:
        normalized.append({"role": "user", "content": question})
    return normalized


@app.post("/api/yms/analyses/{analysis_id}/followup")
async def yms_followup(analysis_id: str, req: FollowupRequest, request: Request) -> dict[str, Any]:
    """Multi-turn follow-up Q&A grounded in a completed YMS analysis report and tool trace."""
    cfg = get_settings()
    _assert_same_origin_for_mutation(request, cfg)
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="追问内容不能为空。")

    def _load_followup_analysis() -> tuple[YmsSqliteStore, dict[str, Any] | None]:
        store = _open_sqlite_store_sync(cfg)
        return store, store.get_analysis(analysis_id)

    sdb, rec = await asyncio.to_thread(_load_followup_analysis)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")

    if not cfg.deepseek_api_key:
        return {
            "analysis_id": analysis_id,
            "answer": _build_offline_followup_answer(rec, "离线追问回复"),
            "fallback": True,
        }

    max_llm_calls = int(getattr(cfg, "max_daily_llm_calls", 500) or 0)
    if not await asyncio.to_thread(sdb.check_and_increment_usage, "llm", max_llm_calls):
        return {
            "analysis_id": analysis_id,
            "answer": _build_offline_followup_answer(rec, "降级追问回复 · 日调用限额熔断"),
            "fallback": True,
        }

    context_json = _build_followup_context(rec)
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "你是半导体 YMS 良率归因助手。仅基于下方已完成的归因报告与工具实测证据链上下文，"
                "结合多轮对话历史，简洁、专业地回答工程师的追问（200字以内，优先引用具体证据 ID 如 STAT-01、SQL-01、FDC-01、KB-01），"
                "禁止编造未出现的数据。\n\n"
                f"已完成归因上下文：{context_json}"
            ),
        }
    ]
    messages.extend(_normalize_followup_turns(req.history, question))

    try:
        async with borrow_async_client(timeout=25.0) as client:
            resp = await client.post(
                f"{cfg.deepseek_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {cfg.deepseek_api_key}", "Content-Type": "application/json"},
                json={"model": cfg.deepseek_model, "messages": messages, "temperature": 0.2, "max_tokens": 500},
            )
            resp.raise_for_status()
            data = resp.json()
        data_dict = data if isinstance(data, dict) else {}
        usage = data_dict.get("usage") if isinstance(data_dict.get("usage"), dict) else {}
        safe_tok = safe_nonneg_int(usage.get("total_tokens"))
        if safe_tok > 0:
            await asyncio.to_thread(sdb.add_tokens, safe_tok)
        raw_choices = data_dict.get("choices")
        choices = raw_choices if isinstance(raw_choices, list) else []
        first_choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        msg_obj = first_choice.get("message") if isinstance(first_choice.get("message"), dict) else {}
        answer = normalize_message_content(msg_obj.get("content")).strip()
        if not answer:
            return {
                "analysis_id": analysis_id,
                "answer": _build_offline_followup_answer(rec, "降级追问回复 · 空响应"),
                "fallback": True,
            }
        return {"analysis_id": analysis_id, "answer": answer, "fallback": False}
    except Exception as exc:
        return {
            "analysis_id": analysis_id,
            "answer": _build_offline_followup_answer(rec, f"降级追问回复 · {type(exc).__name__}"),
            "fallback": True,
        }


_BENCHMARKS_CACHE_LOCK = threading.Lock()
_BENCHMARKS_CACHE: tuple[tuple[Any, ...], dict[str, Any]] | None = None
_BENCHMARK_FILES: dict[str, str] = {
    "vision": "eval_vision_ablation.json",
    "commonality": "eval_commonality.json",
    "sql": "eval_sql_trajectory.json",
    "e2e": "eval_e2e.json",
    "load_test": "load_test.json",
}


def clear_benchmarks_cache() -> None:
    """Clear the in-process mtime-keyed benchmarks report cache."""
    global _BENCHMARKS_CACHE
    with _BENCHMARKS_CACHE_LOCK:
        _BENCHMARKS_CACHE = None


def _read_benchmarks_sync(reports_dir: Any | None = None) -> dict[str, Any]:
    global _BENCHMARKS_CACHE
    from app.config import BASE_DIR

    target_dir = reports_dir if reports_dir is not None else (BASE_DIR / "reports")
    sig_parts: list[Any] = [str(target_dir.resolve())]
    for key, fname in _BENCHMARK_FILES.items():
        p = target_dir / fname
        try:
            st = p.stat()
            sig_parts.append((key, True, int(st.st_mtime_ns), int(st.st_size), int(st.st_ctime_ns)))
        except OSError:
            sig_parts.append((key, False, 0, 0, 0))
    sig = tuple(sig_parts)

    with _BENCHMARKS_CACHE_LOCK:
        if _BENCHMARKS_CACHE is not None and _BENCHMARKS_CACHE[0] == sig:
            return deepcopy(_BENCHMARKS_CACHE[1])

    out: dict[str, Any] = {}
    for key, fname in _BENCHMARK_FILES.items():
        p = target_dir / fname
        if p.exists():
            try:
                out[key] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                out[key] = None
        else:
            out[key] = None

    with _BENCHMARKS_CACHE_LOCK:
        _BENCHMARKS_CACHE = (sig, out)
    return deepcopy(out)


@app.get("/api/hub/benchmarks")
async def hub_benchmarks() -> dict[str, Any]:
    """Expose reproducible 4-layer evaluation and load-test reports for in-app inspection."""
    return await asyncio.to_thread(_read_benchmarks_sync)


@app.get("/api/hub/observability")
async def hub_observability(
    trend_limit: int = Query(default=14, ge=1, le=50),
    days_limit: int = Query(default=7, ge=1, le=30),
) -> dict[str, Any]:
    """Aggregate daily LLM/VLM quotas, routing ratios, HITL confirmation rate, and latency/token trends."""
    cfg = get_settings()

    def _run() -> dict[str, Any]:
        return _open_sqlite_store_sync(cfg).get_observability_summary(
            max_daily_llm_calls=cfg.max_daily_llm_calls,
            max_daily_vlm_calls=cfg.max_daily_vlm_calls,
            trend_limit=trend_limit,
            days_limit=days_limit,
        )

    summary = await asyncio.to_thread(_run)
    summary["models"] = {
        "deepseek_model": cfg.deepseek_model,
        "deepseek_configured": bool(cfg.deepseek_api_key),
        "vlm_model": cfg.vlm_model if cfg.vlm_api_key else None,
        "vlm_enabled": bool(cfg.vlm_api_key and cfg.vision_vlm_enabled),
    }
    return summary


_FDC_PROXY_ALLOWLIST: dict[str, tuple[re.Pattern[str], ...]] = {
    "GET": (
        re.compile(r"^api/alarms$"),
        re.compile(r"^api/settings$"),
        re.compile(r"^api/audit/summary$"),
        re.compile(r"^api/knowledge/search$"),
        re.compile(r"^api/knowledge/cases$"),
        re.compile(r"^api/wafers/[A-Za-z0-9_.:-]+(?:/channel)?$"),
        re.compile(r"^api/analyses/[A-Za-z0-9_-]+/export$"),
    ),
    "POST": (
        re.compile(r"^api/analyses/stream$"),
        re.compile(r"^api/uploads/analyze/stream$"),
        re.compile(r"^api/analyses/[A-Za-z0-9_-]+/(?:followup|review|promote-case)$"),
    ),
    "PUT": (
        re.compile(r"^api/settings$"),
    ),
}
_FDC_PROXY_ADMIN_KEY_ROUTES = {("PUT", "api/settings")}
_MAX_FDC_PROXY_UPLOAD_BYTES = 10 * 1024 * 1024
_MAX_FDC_PROXY_BODY_BYTES = 2 * 1024 * 1024
_MAX_FDC_PROXY_RESPONSE_BYTES = 16 * 1024 * 1024
_MAX_FDC_PROXY_ERROR_BYTES = 4096
_MAX_CONCURRENT_FDC_SSE_STREAMS = 16
_FDC_SSE_SEMAPHORES: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakKeyDictionary()


def _get_fdc_sse_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _FDC_SSE_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(_MAX_CONCURRENT_FDC_SSE_STREAMS)
        _FDC_SSE_SEMAPHORES[loop] = sem
    return sem


async def _iter_body_and_release(body_holder: list[bytes], chunk_size: int = 65536):
    """Stream a buffered request body once in chunks and release memory before SSE response streaming."""
    if not body_holder:
        return
    data = body_holder.pop()
    try:
        view = memoryview(data)
        for offset in range(0, len(view), chunk_size):
            yield bytes(view[offset : offset + chunk_size])
        view.release()
    finally:
        data = b""


async def _read_bounded_upstream_bytes(
    upstream: Any,
    max_bytes: int,
    *,
    truncate: bool = False,
) -> bytes:
    """Read upstream response body with an upper byte bound so oversized FDC responses cannot OOM 2GB ECS."""
    if not truncate:
        raw_cl = (upstream.headers.get("content-length") if hasattr(upstream, "headers") else None) or ""
        if raw_cl:
            try:
                if int(raw_cl) > max_bytes:
                    raise HTTPException(
                        status_code=502,
                        detail=f"FDC 上游响应体超过代理上限 ({max(1, max_bytes // (1024 * 1024))}MB)。",
                    )
            except ValueError:
                pass

    if hasattr(upstream, "aiter_bytes"):
        chunks: list[bytes] = []
        total = 0
        async for chunk in upstream.aiter_bytes():
            if not chunk:
                continue
            if total + len(chunk) > max_bytes:
                if truncate:
                    rem = max_bytes - total
                    if rem > 0:
                        chunks.append(chunk[:rem])
                    break
                raise HTTPException(
                    status_code=502,
                    detail=f"FDC 上游响应体超过代理上限 ({max(1, max_bytes // (1024 * 1024))}MB)。",
                )
            chunks.append(chunk)
            total += len(chunk)
        if not chunks:
            return b""
        if len(chunks) == 1:
            return chunks[0]
        return b"".join(chunks)

    raw_bytes = await upstream.aread() if hasattr(upstream, "aread") else bytes(getattr(upstream, "content", b"") or b"")
    if len(raw_bytes) > max_bytes:
        if truncate:
            return raw_bytes[:max_bytes]
        raise HTTPException(
            status_code=502,
            detail=f"FDC 上游响应体超过代理上限 ({max(1, max_bytes // (1024 * 1024))}MB)。",
        )
    return raw_bytes


def _sanitize_fdc_proxy_json_bytes(subpath: str, content: bytes) -> bytes:
    """Run BFF alarm deduplication, waveform time-sorting, and strict JSON sanitization off the event loop."""
    try:
        data = json.loads(content.decode("utf-8"))
        modified = False
        if subpath == "api/alarms" and isinstance(data, list):
            seen: set[str] = set()
            deduped = []
            for item in data:
                if not isinstance(item, dict):
                    continue
                wid = str(item.get("wafer_id") or "")
                if wid and wid not in seen:
                    seen.add(wid)
                    deduped.append(item)
            data = deduped
            modified = True
        elif subpath.startswith("api/wafers/") and isinstance(data, dict):
            if isinstance(data.get("plot_series"), dict):
                for k, pts in data["plot_series"].items():
                    if isinstance(pts, list):
                        data["plot_series"][k] = sorted(pts, key=_safe_time_sort_key)
                modified = True
            if isinstance(data.get("series"), list):
                data["series"] = sorted(data["series"], key=_safe_time_sort_key)
                modified = True
        if modified:
            return json.dumps(
                sanitize_json_value(data),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
    except Exception:
        pass
    return content


async def _make_fdc_stream_proxy_generator(
    *,
    method: str,
    target_url: str,
    req_headers: dict[str, str],
    body_holder: list[bytes],
    sse_semaphore: asyncio.Semaphore,
):
    """Module-level SSE proxy generator using the dedicated SSE pool without pinning request bodies."""
    acquired = False
    try:
        try:
            await asyncio.wait_for(sse_semaphore.acquire(), timeout=1.5)
            acquired = True
        except asyncio.TimeoutError:
            body_holder.clear()
            err_evt = json.dumps(
                {"stage": "error", "message": "当前 FDC 流式排障并发已达上限，请稍后重试。"},
                ensure_ascii=False,
            )
            yield f"data: {err_evt}\n\n".encode("utf-8")
            return

        stream_headers = dict(req_headers)
        if not body_holder or not body_holder[0]:
            body_holder.clear()
            stream_content: Any = b""
        elif is_async_client_mocked():
            stream_content = body_holder.pop()
        else:
            stream_headers["Content-Length"] = str(len(body_holder[0]))
            stream_content = _iter_body_and_release(body_holder)

        async with borrow_async_sse_client(
            timeout=httpx.Timeout(connect=3.0, read=35.0, write=5.0, pool=3.0)
        ) as client:
            async with client.stream(
                method, target_url, headers=stream_headers, content=stream_content
            ) as upstream:
                body_holder.clear()
                if upstream.status_code >= 400:
                    err_bytes = await _read_bounded_upstream_bytes(
                        upstream, _MAX_FDC_PROXY_ERROR_BYTES, truncate=True
                    )
                    err_raw = err_bytes.decode("utf-8", errors="replace").strip()
                    err_detail = err_raw[:300]
                    try:
                        parsed_err = json.loads(err_raw)
                        if isinstance(parsed_err, dict) and parsed_err.get("detail"):
                            d_val = parsed_err["detail"]
                            err_detail = d_val if isinstance(d_val, str) else json.dumps(d_val, ensure_ascii=False)
                    except Exception:
                        pass
                    err_evt = json.dumps(
                        {
                            "stage": "error",
                            "message": f"FDC 上游返回 HTTP {upstream.status_code}: {err_detail or '请求失败'}",
                        },
                        ensure_ascii=False,
                    )
                    yield f"data: {err_evt}\n\n".encode("utf-8")
                    return
                async for chunk in upstream.aiter_bytes():
                    yield chunk
    except Exception as exc:
        body_holder.clear()
        err_evt = json.dumps(
            {"stage": "error", "message": f"FDC 流式连接超时或中断 ({type(exc).__name__})"},
            ensure_ascii=False,
        )
        yield f"data: {err_evt}\n\n".encode("utf-8")
    finally:
        body_holder.clear()
        if acquired:
            sse_semaphore.release()


def _safe_time_sort_key(point: Any) -> float:
    if not isinstance(point, dict):
        return float("inf")
    raw = point.get("time")
    if isinstance(raw, bool) or raw is None:
        return 0.0
    try:
        val = float(raw)
        return val if math.isfinite(val) else float("inf")
    except (TypeError, ValueError):
        return float("inf")


def _validate_fdc_proxy_target(method: str, subpath: str) -> str:
    """Enforce strict method & path allowlist for /fdc-proxy to prevent admin key leakage or traversal."""
    normalized = subpath.strip("/")
    segments = normalized.split("/") if normalized else []
    if (
        not normalized
        or "\\" in subpath
        or "\x00" in subpath
        or "%" in normalized
        or "//" in subpath
        or "." in segments
        or ".." in segments
    ):
        raise HTTPException(status_code=403, detail="Disallowed /fdc-proxy path.")
    patterns = _FDC_PROXY_ALLOWLIST.get(method.upper())
    if not patterns or not any(p.fullmatch(normalized) for p in patterns):
        raise HTTPException(status_code=403, detail="Disallowed /fdc-proxy method or path.")
    return normalized


async def _read_bounded_body(
    request: Request,
    max_bytes: int,
    label: str = "/fdc-proxy",
) -> bytes:
    """Incrementally read request body up to max_bytes so chunked payloads cannot exhaust 2GB ECS RAM."""
    limit_mb = max(1, max_bytes // (1024 * 1024))
    raw_content_length = request.headers.get("content-length")
    if raw_content_length:
        try:
            if int(raw_content_length) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"请求体超过 {label} 上限 ({limit_mb}MB)。",
                )
        except ValueError:
            pass

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        if total + len(chunk) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"请求体超过 {label} 上限 ({limit_mb}MB)。",
            )
        chunks.append(chunk)
        total += len(chunk)
    if not chunks:
        return b""
    if len(chunks) == 1:
        return chunks[0]
    out = b"".join(chunks)
    chunks.clear()
    return out


@app.api_route("/fdc-proxy/{subpath:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"], include_in_schema=False)
@app.api_route("/fdc-proxy", methods=["GET", "POST", "PUT", "DELETE", "PATCH"], include_in_schema=False)
async def fdc_reverse_proxy(request: Request, subpath: str = "") -> Response:
    """Same-origin BFF reverse proxy for semiconductor-fdc-agent with strict allowlist, timeout isolation, dedup, and time-sorting."""
    method = request.method.upper()
    subpath = _validate_fdc_proxy_target(method, subpath)
    cfg = get_settings()
    if method in {"POST", "PUT", "DELETE", "PATCH"}:
        _assert_same_origin_for_mutation(request, cfg)
    base = cfg.fdc_base_url.rstrip("/")
    query_str = request.url.query
    # Fix P0 #3: /api/knowledge/cases requires query param `q` on :8001; inject default q= if missing
    if subpath == "api/knowledge/cases":
        existing_keys = {k for k, _ in parse_qsl(query_str, keep_blank_values=True)}
        if "q" not in existing_keys:
            query_str = f"{query_str}&q=" if query_str else "q="
    target_url = f"{base}/{subpath}"
    if query_str:
        target_url = f"{target_url}?{query_str}"

    req_headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower()
        not in {
            "host",
            "content-length",
            "accept-encoding",
            "x-api-key",
            "authorization",
            "cookie",
            "transfer-encoding",
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailers",
            "upgrade",
        }
    }
    if cfg.fdc_admin_api_key and (method, subpath) in _FDC_PROXY_ADMIN_KEY_ROUTES:
        req_headers["X-API-Key"] = cfg.fdc_admin_api_key

    max_body = (
        _MAX_FDC_PROXY_UPLOAD_BYTES
        if subpath == "api/uploads/analyze/stream"
        else _MAX_FDC_PROXY_BODY_BYTES
    )
    body = await _read_bounded_body(request, max_body)

    # Stream SSE endpoints only on allowlisted streaming paths so Accept header spoofing cannot bypass BFF hygiene
    if subpath.endswith("/stream"):
        fdc_sse_sem = _get_fdc_sse_semaphore()
        if fdc_sse_sem.locked():
            raise HTTPException(
                status_code=503,
                detail="当前 FDC 流式排障并发已达上限，请稍后重试。",
            )
        body_holder = [body]
        del body
        return StreamingResponse(
            _make_fdc_stream_proxy_generator(
                method=request.method,
                target_url=target_url,
                req_headers=req_headers,
                body_holder=body_holder,
                sse_semaphore=fdc_sse_sem,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        read_timeout = 35.0 if request.method in {"POST", "PUT", "PATCH"} else 12.0
        async with borrow_async_client(
            timeout=httpx.Timeout(connect=3.0, read=read_timeout, write=5.0, pool=3.0)
        ) as client:
            if is_async_client_mocked():
                upstream = await client.request(
                    request.method, target_url, headers=req_headers, content=body
                )
                upstream_status = upstream.status_code
                upstream_headers = upstream.headers
                content = upstream.content
                if len(content) > _MAX_FDC_PROXY_RESPONSE_BYTES:
                    raise HTTPException(
                        status_code=502,
                        detail=f"FDC 上游响应体超过代理上限 ({_MAX_FDC_PROXY_RESPONSE_BYTES // (1024 * 1024)}MB)。",
                    )
            else:
                async with client.stream(
                    request.method, target_url, headers=req_headers, content=body
                ) as upstream:
                    upstream_status = upstream.status_code
                    upstream_headers = upstream.headers
                    content = await _read_bounded_upstream_bytes(
                        upstream, _MAX_FDC_PROXY_RESPONSE_BYTES, truncate=False
                    )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=504,
            detail=f"FDC upstream timeout/unreachable: {type(exc).__name__}",
        ) from exc

    resp_headers = {
        k: v
        for k, v in upstream_headers.items()
        if k.lower()
        not in {
            "x-frame-options",
            "content-security-policy",
            "content-encoding",
            "content-length",
            "transfer-encoding",
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailers",
            "upgrade",
            "set-cookie",
        }
        and not k.lower().startswith("access-control-")
    }
    content_type = upstream_headers.get("content-type", "")

    # BFF data hygiene: deduplicate alarms & sort waveform series by ascending time off the event loop
    if (
        upstream_status == 200
        and "application/json" in content_type
        and (subpath == "api/alarms" or subpath.startswith("api/wafers/"))
    ):
        content = await asyncio.to_thread(_sanitize_fdc_proxy_json_bytes, subpath, content)

    return Response(
        content=content,
        status_code=upstream_status,
        headers=resp_headers,
        media_type=content_type.split(";")[0] if content_type else None,
    )


from app.a2a_router import router as a2a_router

app.include_router(a2a_router)

# Serve built React frontend when frontend/dist exists
_cfg = get_settings()
if _cfg.frontend_dist_dir.exists() and (_cfg.frontend_dist_dir / "index.html").exists():
    assets_dir = _cfg.frontend_dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(
            str(_cfg.frontend_dist_dir / "index.html"),
            headers={"Cache-Control": "no-cache"},
        )
