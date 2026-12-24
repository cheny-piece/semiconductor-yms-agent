/**
 * Extract a concise human-readable error message from a JSON payload or text body,
 * preventing raw JSON strings from leaking into UI alert banners.
 */
export function extractErrorMessage(payload, status = 500) {
  const fallback = status ? `HTTP ${status}` : "请求失败";
  if (payload == null) return fallback;

  let obj = payload;
  if (typeof payload === "string") {
    const trimmed = payload.trim();
    if (!trimmed) return fallback;
    if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
      try {
        obj = JSON.parse(trimmed);
      } catch {
        return trimmed;
      }
    } else {
      return trimmed;
    }
  }

  if (typeof obj === "object" && !Array.isArray(obj)) {
    if (typeof obj.detail === "string" && obj.detail.trim()) return obj.detail.trim();
    if (obj.detail && typeof obj.detail === "object") {
      if (typeof obj.detail.message === "string" && obj.detail.message.trim()) {
        return obj.detail.message.trim();
      }
      if (typeof obj.detail.error === "string" && obj.detail.error.trim()) {
        return obj.detail.error.trim();
      }
    }
    if (typeof obj.message === "string" && obj.message.trim()) return obj.message.trim();
    if (typeof obj.error === "string" && obj.error.trim()) return obj.error.trim();
    return fallback;
  }

  return fallback;
}

/**
 * Safely read and format an error message from a non-OK Fetch Response.
 */
export async function readHttpError(resp) {
  if (!resp) return "请求失败";
  try {
    const raw = await resp.text();
    return extractErrorMessage(raw, resp.status);
  } catch {
    return resp.status ? `HTTP ${resp.status}` : "请求失败";
  }
}
