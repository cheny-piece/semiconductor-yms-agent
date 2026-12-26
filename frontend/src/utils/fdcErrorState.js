/**
 * Scoped error channel state helpers for FdcWorkbenchView.
 *
 * Isolating async error domains prevents a late-resolving wafer detail,
 * sensor channel, or alarm refresh from silently wiping out an active SSE
 * diagnosis error banner, while allowing targeted clearing on wafer switches
 * or retries.
 */

export const FDC_ERROR_SCOPES = ["alarms", "detail", "channel", "analysis", "followup"];

export function createEmptyFdcErrors() {
  return {
    alarms: "",
    detail: "",
    channel: "",
    analysis: "",
    followup: "",
  };
}

export function setScopedFdcError(prev, scope, message) {
  const base = prev && typeof prev === "object" ? prev : createEmptyFdcErrors();
  if (!FDC_ERROR_SCOPES.includes(scope)) return base;
  const nextMsg = typeof message === "string" ? message.trim() : "";
  if (base[scope] === nextMsg) return base;
  return { ...base, [scope]: nextMsg };
}

export function clearScopedFdcErrors(prev, scopes) {
  const base = prev && typeof prev === "object" ? prev : createEmptyFdcErrors();
  if (!Array.isArray(scopes) || scopes.length === 0) return base;
  let changed = false;
  const next = { ...base };
  for (const scope of scopes) {
    if (FDC_ERROR_SCOPES.includes(scope) && next[scope] !== "") {
      next[scope] = "";
      changed = true;
    }
  }
  return changed ? next : base;
}

export function getActiveFdcErrorEntries(errors) {
  if (!errors || typeof errors !== "object") return [];
  const entries = [];
  for (const scope of FDC_ERROR_SCOPES) {
    const message = typeof errors[scope] === "string" ? errors[scope].trim() : "";
    if (message) {
      entries.push({ scope, message });
    }
  }
  return entries;
}
