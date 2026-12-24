/**
 * Rehydrate UI diagnostic state (ONNX, VLM, commonality, tool calls) from a persisted analysis trace.
 */
export function extractReplayFromTrace(trace) {
  let classifyData = null;
  let vlmData = null;
  let commonalityData = null;
  const toolCalls = [];

  if (!Array.isArray(trace)) {
    return { classifyData, vlmData, commonalityData, toolCalls };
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
    }
  }

  return { classifyData, vlmData, commonalityData, toolCalls };
}
