function toFiniteNumber(raw) {
  if (raw === null || raw === undefined || typeof raw === "boolean") return null;
  if (typeof raw === "string" && raw.trim() === "") return null;
  const num = Number(raw);
  return Number.isFinite(num) ? num : null;
}

/**
 * Sanitize and sort FDC waveform points so NaN/Infinity/null/unsorted samples
 * never break SVG coordinate computation.
 *
 * @param {Array<object>|null|undefined} points
 * @returns {{ points: Array<{time:number,value:number,ref:number,ref_std:number}>, minY: number, maxY: number, spanY: number } | null}
 */
export function sanitizeWaveformPoints(points) {
  if (!Array.isArray(points) || points.length < 2) return null;

  const cleaned = [];
  for (let i = 0; i < points.length; i += 1) {
    const p = points[i];
    if (!p || typeof p !== "object") continue;
    const value = toFiniteNumber(p.value);
    const ref = toFiniteNumber(p.ref);
    if (value === null || ref === null) continue;
    const rawStd = toFiniteNumber(p.ref_std);
    const refStd = rawStd !== null && rawStd >= 0 ? rawStd : 0;
    const rawTime = toFiniteNumber(p.time);
    const time = rawTime !== null ? rawTime : i;
    cleaned.push({ time, value, ref, ref_std: refStd, _idx: i });
  }

  if (cleaned.length < 2) return null;

  cleaned.sort((a, b) => a.time - b.time || a._idx - b._idx);

  let minY = Infinity;
  let maxY = -Infinity;
  const normalized = cleaned.map(({ time, value, ref, ref_std }) => {
    const hi = ref + 2 * ref_std;
    const lo = ref - 2 * ref_std;
    if (value < minY) minY = value;
    if (value > maxY) maxY = value;
    if (hi > maxY) maxY = hi;
    if (lo < minY) minY = lo;
    return { time, value, ref, ref_std };
  });

  if (!Number.isFinite(minY) || !Number.isFinite(maxY)) return null;
  if (maxY - minY < 1e-6) {
    minY -= 1;
    maxY += 1;
  }

  return {
    points: normalized,
    minY,
    maxY,
    spanY: maxY - minY,
  };
}
