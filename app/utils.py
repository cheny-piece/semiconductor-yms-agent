from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_JSON_STRUCT_TOKEN_RE = re.compile(r'"(?:\\.|[^"\\])*"|[{\[\]}]')
CUSTOM_UPLOAD_LOT_ID = "CUSTOM_UPLOAD"
DEFAULT_MAX_JSON_DEPTH = 64


def exceeds_json_nesting_depth(text: Any, *, max_depth: int = DEFAULT_MAX_JSON_DEPTH) -> bool:
    """Return True if a JSON text nests objects/arrays deeper than max_depth (ignoring braces inside string literals)."""
    if not isinstance(text, str) or not text:
        return False
    safe_limit = max(1, int(max_depth))
    # Fast C-level precheck: if total opening delimiters cannot exceed safe_limit, nesting cannot either.
    if text.count("{") + text.count("[") <= safe_limit:
        return False
    depth = 0
    for match in _JSON_STRUCT_TOKEN_RE.finditer(text):
        tok = match.group(0)
        if tok[0] == '"':
            continue
        if tok == "{" or tok == "[":
            depth += 1
            if depth > safe_limit:
                return True
        else:
            if depth > 0:
                depth -= 1
    return False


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


def normalize_message_content(content: Any) -> str:
    """Normalize OpenAI-compatible string or multimodal content-part lists into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def extract_json_object(text: Any, *, max_depth: int = DEFAULT_MAX_JSON_DEPTH) -> dict[str, Any] | None:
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
        if exceeds_json_nesting_depth(candidate, max_depth=max_depth):
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, RecursionError):
            pass

        match = re.search(r"\{[\s\S]*\}", candidate)
        if match:
            snippet = match.group(0)
            if not exceeds_json_nesting_depth(snippet, max_depth=max_depth):
                try:
                    obj = json.loads(snippet)
                    if isinstance(obj, dict):
                        return obj
                except (json.JSONDecodeError, RecursionError):
                    pass

        # Fallback: scan individual '{' offsets when surrounding prose contains stray braces
        idx = candidate.find("{")
        attempts = 0
        while idx != -1 and attempts < 256:
            attempts += 1
            try:
                obj, _ = decoder.raw_decode(candidate, idx)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            except RecursionError:
                break
            idx = candidate.find("{", idx + 1)

    return None


def sanitize_json_value(value: Any, *, max_depth: int = DEFAULT_MAX_JSON_DEPTH) -> Any:
    """Iteratively replace non-finite floats with None, normalize NumPy scalars, and guard depth/cycles for RFC 8259 JSON."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        return fv if math.isfinite(fv) else None
    if not isinstance(value, (dict, list, tuple)):
        return value

    safe_depth = max(1, int(max_depth))
    root_holder: list[Any] = [None]
    active_ids: set[int] = set()
    stack: list[tuple[Any, ...]] = [("enter", value, root_holder, 0, 0)]

    while stack:
        frame = stack.pop()
        if frame[0] == "exit":
            active_ids.discard(frame[1])
            continue

        _, obj, parent, key, depth = frame
        if obj is None or isinstance(obj, str):
            sanitized: Any = obj
        elif isinstance(obj, (bool, np.bool_)):
            sanitized = bool(obj)
        elif isinstance(obj, (int, np.integer)):
            sanitized = int(obj)
        elif isinstance(obj, (float, np.floating)):
            fv = float(obj)
            sanitized = fv if math.isfinite(fv) else None
        elif isinstance(obj, dict):
            obj_id = id(obj)
            if depth >= safe_depth or obj_id in active_ids:
                sanitized = None
            else:
                sanitized = {}
                active_ids.add(obj_id)
                stack.append(("exit", obj_id))
                items = list(obj.items())
                for k, v in reversed(items):
                    stack.append(("enter", v, sanitized, str(k), depth + 1))
        elif isinstance(obj, (list, tuple)):
            obj_id = id(obj)
            if depth >= safe_depth or obj_id in active_ids:
                sanitized = None
            else:
                sanitized = [None] * len(obj)
                active_ids.add(obj_id)
                stack.append(("exit", obj_id))
                for idx in range(len(obj) - 1, -1, -1):
                    stack.append(("enter", obj[idx], sanitized, idx, depth + 1))
        else:
            sanitized = obj

        parent[key] = sanitized

    return root_holder[0]
