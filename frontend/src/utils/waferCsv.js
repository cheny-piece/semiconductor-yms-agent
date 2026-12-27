/**
 * Parse a 2D wafer matrix CSV (0/1/2) or (x, y, status) coordinate CSV
 * into { waferMap, yieldPct } matching backend parse_wafer_csv semantics.
 * Returns null if the input is invalid, oversized, or non-wafer (e.g. FDC sensor CSV).
 */
function cleanCsvCell(cell) {
  let val = String(cell).trim();
  if (val.length >= 2 && ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'")))) {
    val = val.slice(1, -1).trim();
  }
  return val;
}

function parseStrictNumber(cleaned) {
  if (!cleaned) return Number.NaN;
  return Number(cleaned);
}

const COORD_X_HEADERS = new Set([
  "x",
  "die_x",
  "diex",
  "col",
  "col_x",
  "col_idx",
  "column",
  "x_coord",
  "x_pos",
]);
const COORD_Y_HEADERS = new Set([
  "y",
  "die_y",
  "diey",
  "row",
  "row_y",
  "row_idx",
  "y_coord",
  "y_pos",
]);
const NON_WAFER_HEADERS = new Set([
  "time",
  "pressure",
  "rf pwr",
  "rf_pwr",
  "rf_power",
  "vat valve",
  "vat_valve",
  "bcl3 flow",
  "bcl3_flow",
]);
const NON_WAFER_STATUS_HEADERS = new Set([
  "pressure",
  "power",
  "rf_power",
  "rf_pwr",
  "temp",
  "temperature",
  "flow",
  "voltage",
  "current",
]);
const MAX_ABS_COORD = 1000000;

function normalizeCsvHeader(cell) {
  return cleanCsvCell(cell).toLowerCase().replace(/[\s-]+/g, "_");
}

export function parseWaferCsvLocal(csvText, maxDim = 128, maxCoordRows = maxDim * maxDim) {
  if (typeof csvText !== "string" || maxDim < 1 || maxCoordRows < 1) return null;
  const lines = csvText
    .replace(/^\uFEFF/, "")
    .trim()
    .split(/\r?\n/)
    .map((ln) => ln.trim())
    .filter(Boolean);
  if (!lines.length) return null;

  const firstParts = lines[0].split(",").map((p) => cleanCsvCell(p).toLowerCase());
  const firstNorm = lines[0].split(",").map((p) => normalizeCsvHeader(p));
  if (
    firstParts.some((h) => NON_WAFER_HEADERS.has(h)) ||
    firstNorm.some((h) => NON_WAFER_HEADERS.has(h))
  ) {
    return null;
  }

  let grid = null;

  // Case 1: coordinate table (x, y, status) with strict canonical X/Y column headers
  if (
    firstNorm.length >= 3 &&
    COORD_X_HEADERS.has(firstNorm[0]) &&
    COORD_Y_HEADERS.has(firstNorm[1])
  ) {
    if (NON_WAFER_STATUS_HEADERS.has(firstNorm[2])) return null;
    if (lines.length - 1 > maxCoordRows) return null;
    const coords = [];
    let minX = 0;
    let maxX = 0;
    let minY = 0;
    let maxY = 0;
    for (const ln of lines.slice(1)) {
      const parts = ln.split(",").map((p) => cleanCsvCell(p));
      if (parts.length < 3) continue;
      const fx = parseStrictNumber(parts[0]);
      const fy = parseStrictNumber(parts[1]);
      if (
        !Number.isFinite(fx) ||
        !Number.isFinite(fy) ||
        !Number.isInteger(fx) ||
        !Number.isInteger(fy) ||
        Math.abs(fx) > MAX_ABS_COORD ||
        Math.abs(fy) > MAX_ABS_COORD
      ) {
        return null;
      }
      const x = Math.trunc(fx);
      const y = Math.trunc(fy);

      const valRaw = parts[2].toLowerCase();
      let v = 0;
      if (valRaw === "fail" || valRaw === "f" || valRaw === "defect" || valRaw === "2") {
        v = 2;
      } else if (valRaw === "pass" || valRaw === "p" || valRaw === "ok" || valRaw === "1") {
        v = 1;
      } else {
        const fv = parseStrictNumber(valRaw);
        if (!Number.isFinite(fv) || !Number.isInteger(fv)) return null;
        const iv = Math.trunc(fv);
        v = iv >= 2 ? 2 : iv === 1 ? 1 : 0;
      }

      if (!coords.length) {
        minX = maxX = x;
        minY = maxY = y;
      } else {
        if (x < minX) minX = x;
        else if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        else if (y > maxY) maxY = y;
      }
      if (maxX - minX + 1 > maxDim || maxY - minY + 1 > maxDim) return null;
      coords.push([x, y, v]);
      if (coords.length > maxCoordRows) return null;
    }
    if (!coords.length) return null;

    const w = maxX - minX + 1;
    const h = maxY - minY + 1;

    grid = Array.from({ length: h }, () => Array(w).fill(0));
    for (const [x, y, v] of coords) {
      grid[y - minY][x - minX] = v;
    }
  } else {
    // Case 2: 2D numeric matrix CSV (preserve leading/internal empty cells as 0; early-stop on limits)
    const rows = [];
    let maxW = 0;
    for (const ln of lines) {
      const parts = ln.split(",").map((p) => cleanCsvCell(p));
      while (parts.length > 0 && parts[parts.length - 1] === "") {
        parts.pop();
      }
      if (!parts.length) continue;
      if (rows.length >= maxDim || parts.length > maxDim) return null;
      const row = [];
      for (const p of parts) {
        if (p === "") {
          row.push(0);
          continue;
        }
        const fv = parseStrictNumber(p);
        if (!Number.isFinite(fv)) return null;
        const iv = Math.trunc(fv);
        row.push(iv >= 2 ? 2 : iv === 1 ? 1 : 0);
      }
      if (row.length > maxW) maxW = row.length;
      rows.push(row);
    }
    if (!rows.length) return null;

    const w = maxW;
    const h = rows.length;

    grid = Array.from({ length: h }, (_, rIdx) => {
      const row = Array(w).fill(0);
      for (let cIdx = 0; cIdx < rows[rIdx].length; cIdx++) {
        row[cIdx] = rows[rIdx][cIdx];
      }
      return row;
    });
  }

  let passCount = 0;
  let failCount = 0;
  for (const row of grid) {
    for (const val of row) {
      if (val === 1) passCount += 1;
      else if (val === 2) failCount += 1;
    }
  }
  const totalDies = passCount + failCount;
  if (totalDies === 0) return null;
  const yieldPct = Number(((passCount / totalDies) * 100).toFixed(1));

  return { waferMap: grid, yieldPct };
}
