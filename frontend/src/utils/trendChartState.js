/**
 * Pure state helpers for accessible interactive bar charts (hover/focus preview + click-to-pin).
 * Separating hover/focus preview from pinned selection prevents hover+click self-cancellation.
 */

export function togglePinnedBarId(currentPinnedId, targetId) {
  if (targetId === null || targetId === undefined || targetId === "") {
    return null;
  }
  return currentPinnedId === targetId ? null : targetId;
}

export function clearHoveredBarId(currentHoveredId, targetId) {
  return currentHoveredId === targetId ? null : currentHoveredId;
}

export function resolveActiveBarId(hoveredId, pinnedId, items, idKey = "analysis_id") {
  if (!Array.isArray(items) || items.length === 0) {
    return null;
  }
  const hasId = (candidate) =>
    candidate !== null &&
    candidate !== undefined &&
    candidate !== "" &&
    items.some((item) => item && item[idKey] === candidate);

  if (hasId(hoveredId)) {
    return hoveredId;
  }
  if (hasId(pinnedId)) {
    return pinnedId;
  }
  return null;
}

export function isBarPinned(pinnedId, targetId, items, idKey = "analysis_id") {
  if (
    targetId === null ||
    targetId === undefined ||
    targetId === "" ||
    pinnedId !== targetId ||
    !Array.isArray(items)
  ) {
    return false;
  }
  return items.some((item) => item && item[idKey] === targetId);
}
