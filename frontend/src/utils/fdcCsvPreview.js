/**
 * Build an isolated local FDC sensor waveform preview from uploaded CSV text (<5ms),
 * rejecting wafer-map CSVs and never mixing previous wafer metrics into the preview.
 */

const PREFERRED_FDC_SENSORS = [
  "Pressure",
  "RF Btm Rfl Pwr",
  "RF Pwr",
  "Vat Valve",
  "BCl3 Flow",
  "Cl2 Flow",
];

function cleanHeaderCell(cell) {
  let val = String(cell || "").trim();
  if (
    val.length >= 2 &&
    ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'")))
  ) {
    val = val.slice(1, -1).trim();
  }
  return val;
}

function parseStrictNumber(cell) {
  const cleaned = cleanHeaderCell(cell);
  if (!cleaned) return Number.NaN;
  return Number(cleaned);
}

function isWaferMapHeader(headers) {
  if (!headers.length) return true;
  const lower = headers.map((h) => h.toLowerCase());
  // 2D numeric wafer matrix CSV (all header cells are numeric 0/1/2 values)
  if (lower.every((h) => h !== "" && Number.isFinite(Number(h)))) {
    return true;
  }
  // Coordinate wafer map CSV: (x, y, status) / (die_x, die_y, ...)
  if (
    lower.length >= 3 &&
    ["x", "col", "die_x"].includes(lower[0]) &&
    ["y", "row", "die_y"].includes(lower[1])
  ) {
    return true;
  }
  return false;
}

export function buildLocalFdcCsvPreview(text, filename = "custom.csv", maxCols = 4) {
  if (typeof text !== "string" || !text.trim()) return null;
  const lines = text
    .replace(/^\uFEFF/, "")
    .trim()
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length < 3) return null;

  const headers = lines[0].split(",").map(cleanHeaderCell);
  if (headers.length < 2 || isWaferMapHeader(headers)) {
    return null;
  }

  const timeIdx = headers.findIndex((h) => h.toLowerCase().includes("time"));
  const stepIdx = headers.findIndex((h) => h.toLowerCase() === "step");
  const rows = lines.slice(1).map((l) => l.split(",").map(parseStrictNumber));

  const sensorCols = PREFERRED_FDC_SENSORS.map((name) => headers.indexOf(name))
    .filter((idx) => idx >= 0)
    .slice(0, maxCols);

  if (sensorCols.length === 0) {
    for (let i = 0; i < headers.length && sensorCols.length < maxCols; i++) {
      if (i === timeIdx || i === stepIdx || !headers[i]) continue;
      const finiteCount = rows.reduce((acc, r) => acc + (Number.isFinite(r[i]) ? 1 : 0), 0);
      if (finiteCount >= 2) sensorCols.push(i);
    }
  }

  const previewPlots = {};
  for (const ci of sensorCols) {
    const colName = headers[ci];
    if (!colName) continue;
    const validRows = [];
    for (let ri = 0; ri < rows.length; ri++) {
      const val = rows[ri][ci];
      if (!Number.isFinite(val)) continue;
      const tVal = timeIdx >= 0 && Number.isFinite(rows[ri][timeIdx]) ? rows[ri][timeIdx] : ri;
      const sVal = stepIdx >= 0 && Number.isFinite(rows[ri][stepIdx]) ? rows[ri][stepIdx] : 4;
      validRows.push({ time: tVal, step: sVal, value: val });
    }
    if (validRows.length < 2) continue;

    const mean = validRows.reduce((sum, p) => sum + p.value, 0) / validRows.length;
    const variance =
      validRows.reduce((sum, p) => sum + (p.value - mean) ** 2, 0) / validRows.length;
    const std = Math.sqrt(variance) || 1;

    previewPlots[colName] = validRows.map((p) => ({
      time: p.time,
      step: p.step,
      value: p.value,
      ref: mean,
      ref_std: std * 0.35,
    }));
  }

  if (Object.keys(previewPlots).length === 0) {
    return null;
  }

  return {
    wafer_id: `upload:${filename || "custom.csv"}`,
    is_local_preview: true,
    detection: {},
    multivariate: {},
    modality_breakdown: {},
    multimodal: {},
    causal_analysis: {},
    top_contributors: [],
    all_signals: [],
    plot_series: previewPlots,
  };
}
