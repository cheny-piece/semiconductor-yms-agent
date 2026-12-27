/**
 * Rehydrate UI diagnostic state (ONNX, VLM, commonality, tool calls, verification events)
 * from a persisted analysis trace.
 */
export function extractReplayFromTrace(trace) {
  let classifyData = null;
  let vlmData = null;
  let commonalityData = null;
  const toolCalls = [];
  const verifyEvents = [];

  if (!Array.isArray(trace)) {
    return { classifyData, vlmData, commonalityData, toolCalls, verifyEvents };
  }

  for (const item of trace) {
    if (!item || typeof item !== "object" || !item.data || typeof item.data !== "object") {
      continue;
    }
    if (item.node === "ingest_and_classify") {
      classifyData = item.data;
    } else if (item.node === "vlm_review") {
      vlmData = item.data;
    } else if (item.node === "commonality_engine") {
      commonalityData = item.data;
    } else if (item.node === "tool_call") {
      toolCalls.push(item.data);
    } else if (item.node === "verify_grounding" || item.node === "verify") {
      verifyEvents.push({
        passed: Boolean(item.data.passed),
        ...(item.data.attempt != null ? { attempt: item.data.attempt } : {}),
        errors: Array.isArray(item.data.errors) ? item.data.errors.map((e) => String(e)) : [],
      });
    }
  }

  return { classifyData, vlmData, commonalityData, toolCalls, verifyEvents };
}

/**
 * Extract persisted single-wafer MES routing steps from an analysis trace.
 */
export function extractWaferRoutingFromTrace(trace) {
  if (!Array.isArray(trace)) return [];
  for (const item of trace) {
    if (!item || typeof item !== "object" || item.node !== "wafer_routing" || !item.data || typeof item.data !== "object") {
      continue;
    }
    if (Array.isArray(item.data.steps)) return item.data.steps;
    if (Array.isArray(item.data.routing)) return item.data.routing;
  }
  return [];
}

/**
 * Decode a lightweight wafer_map_snapshot (rows_str or 2D array) into a numeric matrix for WaferMapCanvas.
 */
export function decodeWaferMapSnapshot(snapshot, maxDim = 256) {
  if (!snapshot) return null;

  if (Array.isArray(snapshot)) {
    if (snapshot.length === 0 || snapshot.length > maxDim) return null;
    const width = Array.isArray(snapshot[0]) ? snapshot[0].length : 0;
    if (width === 0 || width > maxDim) return null;
    const matrix = [];
    for (const row of snapshot) {
      if (!Array.isArray(row) || row.length !== width) return null;
      const outRow = [];
      for (const cell of row) {
        const n = Number(cell);
        outRow.push(n === 1 ? 1 : n === 2 ? 2 : 0);
      }
      matrix.push(outRow);
    }
    return matrix;
  }

  if (typeof snapshot === "object" && snapshot.encoding === "rows_str") {
    const rows = snapshot.data;
    if (!Array.isArray(rows) || rows.length === 0 || rows.length > maxDim) return null;
    const first = typeof rows[0] === "string" ? rows[0] : "";
    const width = first.length;
    if (width === 0 || width > maxDim) return null;
    const matrix = [];
    for (const rowStr of rows) {
      if (typeof rowStr !== "string" || rowStr.length !== width) return null;
      const outRow = [];
      for (let i = 0; i < width; i++) {
        const ch = rowStr[i];
        if (ch === "1") outRow.push(1);
        else if (ch === "2") outRow.push(2);
        else if (ch === "0") outRow.push(0);
        else return null;
      }
      matrix.push(outRow);
    }
    return matrix;
  }

  return null;
}

/**
 * Extract a persisted wafer_map_snapshot from analysis trace or report metadata for CUSTOM_UPLOAD replay.
 */
export function extractWaferMapFromTrace(trace, report = null) {
  if (Array.isArray(trace)) {
    for (const item of trace) {
      if (!item || typeof item !== "object" || !item.data || typeof item.data !== "object") {
        continue;
      }
      if (item.node === "ingest_and_classify" && item.data.wafer_map_snapshot) {
        const decoded = decodeWaferMapSnapshot(item.data.wafer_map_snapshot);
        if (decoded) return decoded;
      }
      if (item.node === "wafer_snapshot") {
        const decoded = decodeWaferMapSnapshot(item.data.wafer_map_snapshot || item.data);
        if (decoded) return decoded;
      }
    }
  }
  if (report && typeof report === "object" && report.wafer_map_snapshot) {
    return decodeWaferMapSnapshot(report.wafer_map_snapshot);
  }
  return null;
}
