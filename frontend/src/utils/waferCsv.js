/**
 * Parse a 2D wafer matrix CSV (0/1/2) or (x, y, status) coordinate CSV
 * into { waferMap, yieldPct } matching backend parse_wafer_csv semantics.
 * Returns null if the input is invalid, oversized, or non-wafer (e.g. FDC sensor CSV).
 */
export function parseWaferCsvLocal(csvText, maxDim = 128) {
  if (typeof csvText !== "string") return null;
  const lines = csvText
    .trim()
    .split(/\r?\n/)
    .map((ln) => ln.trim())
    .filter(Boolean);
  if (!lines.length) return null;

  const firstParts = lines[0].split(",").map((p) => p.trim().toLowerCase());
  const nonWaferHeaders = new Set(["time", "pressure", "rf pwr", "vat valve", "bcl3 flow"]);
  if (firstParts.some((h) => nonWaferHeaders.has(h))) {
    return null;
  }

  let grid = null;

  // Case 1: coordinate table (x, y, status)
  if (
    firstParts.length >= 3 &&
    ["x", "col", "die_x"].some((kw) => firstParts[0].includes(kw))
  ) {
    const coords = [];
    for (const ln of lines.slice(1)) {
      const parts = ln.split(",").map((p) => p.trim());
      if (parts.length < 3) continue;
      const fx = Number(parts[0]);
      const fy = Number(parts[1]);
      if (!Number.isFinite(fx) || !Number.isFinite(fy)) continue;
      const x = Math.trunc(fx);
      const y = Math.trunc(fy);

      const valRaw = parts[2].toLowerCase();
      let v = 0;
      if (valRaw === "fail" || valRaw === "f" || valRaw === "defect" || valRaw === "2") {
        v = 2;
      } else if (valRaw === "pass" || valRaw === "p" || valRaw === "ok" || valRaw === "1") {
        v = 1;
      } else {
        const fv = Number(valRaw);
        if (!Number.isFinite(fv)) continue;
        const iv = Math.trunc(fv);
        v = iv >= 2 ? 2 : iv === 1 ? 1 : 0;
      }
      coords.push([x, y, v]);
    }
    if (!coords.length) return null;

    let minX = coords[0][0];
    let maxX = coords[0][0];
    let minY = coords[0][1];
    let maxY = coords[0][1];
    for (const [x, y] of coords) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const w = maxX - minX + 1;
    const h = maxY - minY + 1;
    if (w <= 0 || h <= 0 || w > maxDim || h > maxDim) return null;

    grid = Array.from({ length: h }, () => Array(w).fill(0));
    for (const [x, y, v] of coords) {
      grid[y - minY][x - minX] = v;
    }
  } else {
    // Case 2: 2D numeric matrix CSV
    const rows = [];
    for (const ln of lines) {
      const parts = ln
        .split(",")
        .map((p) => p.trim())
        .filter((p) => p !== "");
      if (!parts.length) continue;
      const row = [];
      for (const p of parts) {
        const fv = Number(p);
        if (!Number.isFinite(fv)) return null;
        const iv = Math.trunc(fv);
        row.push(iv >= 2 ? 2 : iv === 1 ? 1 : 0);
      }
      rows.push(row);
    }
    if (!rows.length) return null;

    const w = Math.max(...rows.map((r) => r.length));
    const h = rows.length;
    if (w <= 0 || h <= 0 || w > maxDim || h > maxDim) return null;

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
  const yieldPct = totalDies > 0 ? Number(((passCount / totalDies) * 100).toFixed(1)) : 0;

  return { waferMap: grid, yieldPct };
}
