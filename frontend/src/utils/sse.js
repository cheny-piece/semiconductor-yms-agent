/**
 * Shared Server-Sent Events (SSE) parser supporting LF (\n\n), CRLF (\r\n\r\n),
 * chunk-split \r\n boundaries, multi-line data: payloads, and stream-end flush.
 */

export function parseSseBlock(block) {
  if (typeof block !== "string" || !block.trim()) return null;
  let eventName = "message";
  const dataLines = [];
  for (const rawLine of block.split("\n")) {
    if (!rawLine || rawLine.startsWith(":")) continue;
    if (rawLine.startsWith("event:")) {
      const name = rawLine.slice(6).trim();
      if (name) eventName = name;
    } else if (rawLine.startsWith("data:")) {
      const val = rawLine.slice(5);
      dataLines.push(val.startsWith(" ") ? val.slice(1) : val);
    }
  }
  if (!dataLines.length) return null;
  const rawData = dataLines.join("\n").trim();
  if (!rawData) return null;
  try {
    return { event: eventName, data: JSON.parse(rawData) };
  } catch {
    return null;
  }
}

export function consumeSseBuffer(buffer, onEvent, flush = false) {
  if (typeof buffer !== "string" || !buffer) return "";

  let work = buffer;
  let trailingCr = "";
  if (!flush && work.endsWith("\r")) {
    work = work.slice(0, -1);
    trailingCr = "\r";
  }

  const normalized = work.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  const parts = normalized.split("\n\n");
  const remainder = flush ? "" : parts.pop() || "";

  for (const part of parts) {
    const parsed = parseSseBlock(part);
    if (parsed && typeof onEvent === "function") {
      onEvent(parsed.event, parsed.data);
    }
  }

  return flush ? "" : `${remainder}${trailingCr}`;
}

export async function readSseStream(resp, onEvent, shouldStop = () => false) {
  if (!resp?.body || typeof resp.body.getReader !== "function") {
    throw new Error("服务端未返回可读 SSE 流");
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let streamDone = false;
  try {
    while (true) {
      if (shouldStop()) break;
      const { done, value } = await reader.read();
      if (done) {
        streamDone = true;
        if (!shouldStop()) {
          buffer += decoder.decode();
          consumeSseBuffer(
            buffer,
            (eventName, data) => {
              if (!shouldStop()) onEvent(eventName, data);
            },
            true
          );
        }
        break;
      }
      if (shouldStop()) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = consumeSseBuffer(
        buffer,
        (eventName, data) => {
          if (!shouldStop()) onEvent(eventName, data);
        },
        false
      );
    }
  } finally {
    if (!streamDone && typeof reader.cancel === "function") {
      try {
        await reader.cancel();
      } catch {
        // Ignore stream cancellation errors during abort/early exit
      }
    }
    if (typeof reader.releaseLock === "function") {
      try {
        reader.releaseLock();
      } catch {
        // Ignore if stream lock was already released
      }
    }
  }
}
