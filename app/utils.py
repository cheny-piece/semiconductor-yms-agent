from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
CUSTOM_UPLOAD_LOT_ID = "CUSTOM_UPLOAD"


def normalize_lot_id(lot_id: Any, *, default: str = "") -> str:
    """Normalize a lot_id string, canonicalizing any case/whitespace variant of CUSTOM_UPLOAD."""
    cleaned = str(lot_id or "").strip()
    if not cleaned:
        return default
    if cleaned.upper() == CUSTOM_UPLOAD_LOT_ID:
        return CUSTOM_UPLOAD_LOT_ID
    return cleaned


def is_custom_upload_lot(lot_id: Any) -> bool:
    """Return True if lot_id represents a standalone CUSTOM_UPLOAD (case/whitespace insensitive)."""
    return normalize_lot_id(lot_id) == CUSTOM_UPLOAD_LOT_ID


def safe_nonneg_int(val: Any) -> int:
    """Safely parse a non-negative integer, rejecting booleans, negatives, NaN/Inf, and invalid strings."""
    if isinstance(val, bool) or val is None:
        return 0
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        return iv if iv >= 0 else 0
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return int(fv) if math.isfinite(fv) and fv >= 0 else 0
    if isinstance(val, str):
        cleaned = val.strip()
        if not cleaned:
            return 0
        try:
            parsed = float(cleaned)
        except ValueError:
            return 0
        return int(parsed) if math.isfinite(parsed) and parsed >= 0 else 0
    return 0


def extract_json_object(text: Any) -> dict[str, Any] | None:
    """Extract a JSON object from LLM/VLM text, prioritizing fenced blocks before raw/brace fallbacks."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None

    candidates: list[str] = [m.group(1).strip() for m in _FENCE_RE.finditer(stripped) if m.group(1).strip()]
    candidates.append(stripped)

    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{[\s\S]*\}", candidate)
        if match:
            try:
                obj = json.loads(match.group(0))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

        # Fallback: scan individual '{' offsets when surrounding prose contains stray braces
        idx = candidate.find("{")
        while idx != -1:
            try:
                obj, _ = decoder.raw_decode(candidate, idx)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            idx = candidate.find("{", idx + 1)

    return None


def sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats with None and normalize NumPy scalars for RFC 8259 JSON."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        return fv if math.isfinite(fv) else None
    if isinstance(value, dict):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(item) for item in value]
    return value
