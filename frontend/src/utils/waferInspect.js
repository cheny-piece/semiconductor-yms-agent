export function getWaferDimensions(waferMap) {
  if (!Array.isArray(waferMap) || waferMap.length === 0) {
    return { rows: 0, cols: 0, valid: false };
  }
  let maxCols = 0;
  for (let r = 0; r < waferMap.length; r += 1) {
    const row = waferMap[r];
    if (Array.isArray(row) && row.length > maxCols) {
      maxCols = row.length;
    }
  }
  if (maxCols <= 0) {
    return { rows: 0, cols: 0, valid: false };
  }
  return { rows: waferMap.length, cols: maxCols, valid: true };
}

export function readDieStatus(waferMap, row, col) {
  if (!Array.isArray(waferMap) || row < 0 || row >= waferMap.length) return 0;
  const rowData = waferMap[row];
  if (!Array.isArray(rowData) || col < 0 || col >= rowData.length) return 0;
  const val = Number(rowData[col]);
  return val === 1 || val === 2 ? val : 0;
}

export function pointToDieCoord(offsetX, offsetY, width, height, rows, cols) {
  if (
    !Number.isFinite(offsetX) ||
    !Number.isFinite(offsetY) ||
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0 ||
    rows <= 0 ||
    cols <= 0
  ) {
    return null;
  }
  const c = Math.floor((offsetX / width) * cols);
  const r = Math.floor((offsetY / height) * rows);
  if (r < 0 || r >= rows || c < 0 || c >= cols) return null;
  return { x: c, y: r };
}

export function isSameDie(a, b) {
  if (a === b) return true;
  if (!a || !b) return false;
  return a.x === b.x && a.y === b.y && a.status === b.status;
}

export function moveDieCursor(current, key, rows, cols) {
  if (rows <= 0 || cols <= 0) return null;
  const base =
    current && Number.isInteger(current.x) && Number.isInteger(current.y)
      ? {
          x: Math.max(0, Math.min(cols - 1, current.x)),
          y: Math.max(0, Math.min(rows - 1, current.y)),
        }
      : { x: Math.floor(cols / 2), y: Math.floor(rows / 2) };

  switch (key) {
    case "ArrowUp":
      return { x: base.x, y: Math.max(0, base.y - 1) };
    case "ArrowDown":
      return { x: base.x, y: Math.min(rows - 1, base.y + 1) };
    case "ArrowLeft":
      return { x: Math.max(0, base.x - 1), y: base.y };
    case "ArrowRight":
      return { x: Math.min(cols - 1, base.x + 1), y: base.y };
    case "Home":
      return { x: 0, y: base.y };
    case "End":
      return { x: cols - 1, y: base.y };
    default:
      return null;
  }
}
