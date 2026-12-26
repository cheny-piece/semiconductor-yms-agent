/**
 * Extract a concise human-readable error message from a JSON payload or text body,
 * preventing raw JSON strings or upstream HTML error pages from leaking into UI alert banners.
 */
const HTML_DOC_RE = /^<(?:!doctype|html|head|body|title|h[1-6]|div|p|center)\b/i;

function formatValidationItems(items) {
  if (!Array.isArray(items) || items.length === 0) return "";
  const formatted = [];
  const seen = new Set();
  for (const item of items) {
    let text = "";
    if (typeof item === "string") {
      text = item.trim();
    } else if (item && typeof item === "object") {
      const msg =
        (typeof item.msg === "string" && item.msg.trim()) ||
        (typeof item.message === "string" && item.message.trim()) ||
        (typeof item.error === "string" && item.error.trim()) ||
        "";
      const locParts = Array.isArray(item.loc)
        ? item.loc
            .map((part) => String(part ?? "").trim())
            .filter((part) => part && !["body", "query", "path", "header"].includes(part))
        : [];
      const field = locParts.length > 0 ? locParts.join(".") : "";
      if (field && msg) text = `${field}: ${msg}`;
      else text = msg || field;
    }
    if (text && !seen.has(text)) {
      seen.add(text);
      formatted.push(text);
      if (formatted.length >= 3) break;
    }
  }
  return formatted.join("；");
}

function summarizePlainText(raw, fallback) {
  const trimmed = raw.trim();
  if (!trimmed) return fallback;
  if (HTML_DOC_RE.test(trimmed)) {
    const titleMatch = trimmed.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    if (titleMatch && titleMatch[1]) {
      const cleanTitle = titleMatch[1].replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
      if (cleanTitle && cleanTitle.length <= 120) return cleanTitle;
    }
    return fallback;
  }
  if (trimmed.length > 240) {
    return `${trimmed.slice(0, 237)}...`;
  }
  return trimmed;
}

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
        return summarizePlainText(trimmed, fallback);
      }
    } else {
      return summarizePlainText(trimmed, fallback);
    }
  }

  if (typeof obj === "object" && !Array.isArray(obj)) {
    if (typeof obj.detail === "string" && obj.detail.trim()) return obj.detail.trim();
    if (Array.isArray(obj.detail)) {
      const summary = formatValidationItems(obj.detail);
      if (summary) return summary;
    }
    if (obj.detail && typeof obj.detail === "object" && !Array.isArray(obj.detail)) {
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
