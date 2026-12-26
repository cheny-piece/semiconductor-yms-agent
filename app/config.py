from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_float(
    value: str | None,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value.strip())
    except ValueError:
        return default
    if not math.isfinite(parsed):
        return default
    if min_val is not None and parsed < min_val:
        return default
    if max_val is not None and parsed > max_val:
        return default
    return parsed


def _as_int(
    value: str | None,
    default: int,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value.strip())
    except ValueError:
        return default
    if min_val is not None and parsed < min_val:
        return default
    if max_val is not None and parsed > max_val:
        return default
    return parsed


def _as_csv_tuple(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None or not value.strip():
        return default
    parts = tuple(item.strip() for item in value.split(",") if item.strip())
    return parts or default


def _resolve_path(raw: str | None, default_rel: str) -> Path:
    val = (raw or "").strip() or default_rel
    p = Path(val)
    return p if p.is_absolute() else (BASE_DIR / p)


@dataclass(frozen=True)
class Settings:
    # LLM (DeepSeek)
    deepseek_api_key: str
    deepseek_base_url: str
    deepseek_model: str

    # Optional VLM (Zhipu GLM-4V-Flash / Aliyun Qwen-VL / SiliconFlow)
    vlm_api_key: str
    vlm_base_url: str
    vlm_model: str
    vision_vlm_enabled: bool
    vision_vlm_confidence_threshold: float
    vision_vlm_margin_threshold: float

    # Paths & Server
    app_host: str
    app_port: int
    duckdb_path: Path
    sqlite_path: Path
    onnx_model_path: Path
    frontend_dist_dir: Path
    registry_path: Path
    fdc_base_url: str
    fdc_admin_api_key: str

    # Limits & Guardrails
    max_daily_llm_calls: int
    max_daily_vlm_calls: int
    normal_yield_fast_pass_threshold: float = 96.0
    max_agent_steps: int = 4
    cors_allow_origins: tuple[str, ...] = ("*",)
    cors_allow_credentials: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv(BASE_DIR / ".env", override=False)
    return Settings(
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").strip().rstrip("/"),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip(),
        vlm_api_key=os.getenv("VLM_API_KEY", "").strip(),
        vlm_base_url=os.getenv("VLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4").strip().rstrip("/"),
        vlm_model=os.getenv("VLM_MODEL", "glm-4v-flash").strip(),
        vision_vlm_enabled=_as_bool(os.getenv("VISION_VLM_ENABLED"), True),
        vision_vlm_confidence_threshold=_as_float(
            os.getenv("VISION_VLM_CONFIDENCE_THRESHOLD"), 0.78, min_val=0.0, max_val=1.0
        ),
        vision_vlm_margin_threshold=_as_float(
            os.getenv("VISION_VLM_MARGIN_THRESHOLD"), 0.18, min_val=0.0, max_val=1.0
        ),
        app_host=os.getenv("APP_HOST", "0.0.0.0").strip(),
        app_port=_as_int(os.getenv("APP_PORT"), 8002, min_val=1, max_val=65535),
        duckdb_path=_resolve_path(os.getenv("DUCKDB_PATH"), "data/yms_analytics.duckdb"),
        sqlite_path=_resolve_path(os.getenv("SQLITE_PATH"), "data/yms_app.db"),
        onnx_model_path=_resolve_path(os.getenv("ONNX_MODEL_PATH"), "models/wafer_classifier.onnx"),
        frontend_dist_dir=BASE_DIR / "frontend" / "dist",
        registry_path=_resolve_path(os.getenv("AGENT_REGISTRY_PATH"), "config/agent_registry.json"),
        fdc_base_url=os.getenv("FDC_BASE_URL", "http://127.0.0.1:8001").strip().rstrip("/"),
        fdc_admin_api_key=os.getenv("FDC_ADMIN_API_KEY", "").strip(),
        max_daily_llm_calls=_as_int(os.getenv("MAX_DAILY_LLM_CALLS"), 500, min_val=0),
        max_daily_vlm_calls=_as_int(os.getenv("MAX_DAILY_VLM_CALLS"), 200, min_val=0),
        cors_allow_origins=_as_csv_tuple(os.getenv("CORS_ALLOW_ORIGINS"), ("*",)),
        cors_allow_credentials=_as_bool(os.getenv("CORS_ALLOW_CREDENTIALS"), False),
    )
