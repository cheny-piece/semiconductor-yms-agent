from __future__ import annotations

import base64
import io
import math
import re
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

DEFECT_CLASSES: list[str] = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
    "none",
]

FEATURE_NAMES: list[str] = [
    "fail_rate",
    "ring_0",
    "ring_1",
    "ring_2",
    "ring_3",
    "ring_4",
    "sector_max",
    "sector_min",
    "sector_std",
    "sector_entropy",
    "center_minus_edge",
    "donut_peak",
    "edge_coverage_16",
    "edge_max_contiguous",
    "cc_count_norm",
    "cc_largest_ratio",
    "cc_largest_aspect",
    "cc_largest_fill",
    "fail_r_mean",
    "fail_r_std",
    "fail_xy_spread",
    "line_peak_h",
    "line_peak_v",
    "line_peak_d1",
    "line_peak_d2",
    "line_peak_max",
    "local_cluster_density",
    "composite_score",
]


def _clean_csv_cell(cell: str) -> str:
    """Trim whitespace and matching outer quotes from a CSV cell."""
    val = cell.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
        val = val[1:-1].strip()
    return val


_COORD_X_HEADERS: frozenset[str] = frozenset(
    {"x", "die_x", "diex", "col", "col_x", "col_idx", "column", "x_coord", "x_pos"}
)
_COORD_Y_HEADERS: frozenset[str] = frozenset(
    {"y", "die_y", "diey", "row", "row_y", "row_idx", "y_coord", "y_pos"}
)
_NON_WAFER_HEADER_TERMS: frozenset[str] = frozenset(
    {
        "time",
        "pressure",
        "rf pwr",
        "rf_pwr",
        "rf_power",
        "vat valve",
        "vat_valve",
        "bcl3 flow",
        "bcl3_flow",
    }
)
_NON_WAFER_STATUS_HEADERS: frozenset[str] = frozenset(
    {"pressure", "power", "rf_power", "rf_pwr", "temp", "temperature", "flow", "voltage", "current"}
)
_MAX_ABS_COORD = 1_000_000


def _normalize_csv_header(cell: str) -> str:
    return re.sub(r"[\s\-]+", "_", _clean_csv_cell(cell).lower())


def parse_wafer_csv(
    csv_text: str,
    max_dim: int = 128,
    max_coord_rows: int | None = None,
) -> np.ndarray:
    """Parse either a 2D matrix CSV or (x, y, status) coordinate CSV into a 2D uint8 wafer map (0=blank, 1=pass, 2=fail)."""
    if not isinstance(csv_text, str):
        raise ValueError("CSV input must be a string.")
    if isinstance(max_dim, bool) or max_dim < 1:
        raise ValueError("max_dim must be >= 1.")
    if isinstance(max_coord_rows, bool):
        raise ValueError("max_coord_rows must be >= 1.")
    coord_limit = max_coord_rows if max_coord_rows is not None else max(max_dim * max_dim, 1)
    if coord_limit < 1:
        raise ValueError("max_coord_rows must be >= 1.")

    normalized_text = csv_text.lstrip("\ufeff").strip()
    lines = [ln.strip() for ln in normalized_text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty wafer CSV input.")

    first_parts = [_clean_csv_cell(p).lower() for p in lines[0].split(",")]
    first_norm = [_normalize_csv_header(p) for p in lines[0].split(",")]
    # Reject non-wafer-map CSV headers cleanly
    if any(h in _NON_WAFER_HEADER_TERMS for h in first_parts) or any(h in _NON_WAFER_HEADER_TERMS for h in first_norm):
        raise ValueError("CSV 文件格式不符合要求，请上传晶圆图 CSV（0/1/2 矩阵或 x,y,status 坐标表）。")

    # Case 1: coordinate table (x, y, status) with strict canonical X/Y column headers
    if len(first_norm) >= 3 and first_norm[0] in _COORD_X_HEADERS and first_norm[1] in _COORD_Y_HEADERS:
        if first_norm[2] in _NON_WAFER_STATUS_HEADERS:
            raise ValueError("CSV 文件格式不符合要求，请上传晶圆图 CSV（0/1/2 矩阵或 x,y,status 坐标表）。")
        if len(lines) - 1 > coord_limit:
            raise ValueError(f"Wafer coordinate rows ({len(lines) - 1}) exceed max allowed {coord_limit}.")
        coords: list[tuple[int, int, int]] = []
        min_x = max_x = min_y = max_y = 0
        for ln in lines[1:]:
            parts = [_clean_csv_cell(p) for p in ln.split(",")]
            if len(parts) < 3:
                continue
            try:
                fx, fy = float(parts[0]), float(parts[1])
                if not (
                    math.isfinite(fx)
                    and math.isfinite(fy)
                    and fx.is_integer()
                    and fy.is_integer()
                    and abs(fx) <= _MAX_ABS_COORD
                    and abs(fy) <= _MAX_ABS_COORD
                ):
                    raise ValueError("Invalid coordinate")
                x, y = int(fx), int(fy)
                val_raw = parts[2].lower()
                if val_raw in {"fail", "f", "defect", "2"}:
                    v = 2
                elif val_raw in {"pass", "p", "ok", "1"}:
                    v = 1
                else:
                    fv = float(val_raw)
                    if not (math.isfinite(fv) and fv.is_integer()):
                        raise ValueError("Invalid die status")
                    iv = int(fv)
                    v = 2 if iv >= 2 else (1 if iv == 1 else 0)
            except (ValueError, OverflowError) as exc:
                raise ValueError("CSV 文件格式不符合要求，请上传晶圆图 CSV（0/1/2 矩阵或 x,y,status 坐标表）。") from exc

            if not coords:
                min_x = max_x = x
                min_y = max_y = y
            else:
                if x < min_x:
                    min_x = x
                elif x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                elif y > max_y:
                    max_y = y
            w_so_far = max_x - min_x + 1
            h_so_far = max_y - min_y + 1
            if w_so_far > max_dim or h_so_far > max_dim:
                raise ValueError(f"Wafer dimensions {h_so_far}x{w_so_far} exceed max allowed {max_dim}x{max_dim}.")
            coords.append((x, y, v))

        if not coords:
            raise ValueError("No valid coordinate rows found in wafer CSV.")
        w = max_x - min_x + 1
        h = max_y - min_y + 1
        grid = np.zeros((h, w), dtype=np.uint8)
        for x, y, v in coords:
            grid[y - min_y, x - min_x] = v
        return grid

    # Case 2: 2D numeric matrix CSV (preserve leading/internal empty cells as 0; early-stop on max_dim)
    rows: list[list[int]] = []
    max_w = 0
    for ln in lines:
        parts = [_clean_csv_cell(p) for p in ln.split(",")]
        while parts and parts[-1] == "":
            parts.pop()
        if not parts:
            continue
        if len(rows) >= max_dim:
            raise ValueError(f"Wafer dimensions exceed max allowed {max_dim}x{max_dim} rows.")
        if len(parts) > max_dim:
            raise ValueError(f"Wafer dimensions exceed max allowed {max_dim}x{max_dim} columns.")
        parsed_row: list[int] = []
        try:
            for p in parts:
                if p == "":
                    parsed_row.append(0)
                    continue
                fv = float(p)
                if not math.isfinite(fv):
                    raise ValueError("Non-finite matrix value")
                parsed_row.append(int(fv))
        except (ValueError, OverflowError) as exc:
            raise ValueError("CSV 文件格式不符合要求，请上传晶圆图 CSV（0/1/2 矩阵或 x,y,status 坐标表）。") from exc
        max_w = max(max_w, len(parsed_row))
        rows.append(parsed_row)
    if not rows:
        raise ValueError("No valid matrix rows found in wafer CSV.")
    w = max_w
    h = len(rows)
    grid = np.zeros((h, w), dtype=np.uint8)
    for r_idx, r in enumerate(rows):
        for c_idx, val in enumerate(r):
            grid[r_idx, c_idx] = 2 if val >= 2 else (1 if val == 1 else 0)
    return grid


def extract_wafer_features(wafer_map: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract a deterministic 28-D spatial feature vector and human-readable summary dict."""
    arr = np.asarray(wafer_map, dtype=np.uint8)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("wafer_map must be a non-empty 2D array.")

    h, w = arr.shape
    valid_mask = arr > 0
    fail_mask = arr == 2
    total_valid = int(valid_mask.sum())
    total_fail = int(fail_mask.sum())

    if total_valid == 0:
        raise ValueError("wafer_map contains zero valid dies (all 0).")

    fail_rate = total_fail / float(total_valid)
    yield_pct = round((1.0 - fail_rate) * 100.0, 2)

    ys, xs = np.indices((h, w))
    valid_y = ys[valid_mask]
    valid_x = xs[valid_mask]
    cy = float(valid_y.mean())
    cx = float(valid_x.mean())
    ry = max(float(valid_y.max() - valid_y.min()) / 2.0, 1.0)
    rx = max(float(valid_x.max() - valid_x.min()) / 2.0, 1.0)

    ny = (ys - cy) / ry
    nx = (xs - cx) / rx
    r = np.sqrt(nx * nx + ny * ny)
    r_max = max(float(r[valid_mask].max()), 1e-6)
    rn = r / r_max
    theta = (np.arctan2(ny, nx) + np.pi) / (2.0 * np.pi)  # [0, 1)

    # 5 radial rings
    ring_edges = [0.0, 0.25, 0.45, 0.65, 0.82, 1.05]
    rings: list[float] = []
    for i in range(5):
        m = valid_mask & (rn >= ring_edges[i]) & (rn < ring_edges[i + 1])
        cnt = int(m.sum())
        rings.append(float((fail_mask & m).sum()) / cnt if cnt > 0 else 0.0)

    # 8 angular sectors
    sectors: list[float] = []
    for i in range(8):
        m = valid_mask & (theta >= i / 8.0) & (theta < (i + 1) / 8.0)
        cnt = int(m.sum())
        sectors.append(float((fail_mask & m).sum()) / cnt if cnt > 0 else 0.0)
    sec_arr = np.array(sectors, dtype=np.float32)
    sector_max = float(sec_arr.max())
    sector_min = float(sec_arr.min())
    sector_std = float(sec_arr.std())
    sec_sum = float(sec_arr.sum())
    if sec_sum > 1e-8:
        p_sec = sec_arr / sec_sum
        sector_entropy = float(-np.sum(p_sec * np.log(p_sec + 1e-12)) / np.log(8.0))
    else:
        sector_entropy = 1.0

    center_minus_edge = rings[0] - rings[4]
    donut_peak = max(rings[1], rings[2]) - 0.5 * (rings[0] + rings[4])

    # 16 outer edge bins for Edge-Ring vs Edge-Loc separation
    outer_mask = valid_mask & (rn >= 0.78)
    edge_hot: list[int] = []
    for i in range(16):
        m = outer_mask & (theta >= i / 16.0) & (theta < (i + 1) / 16.0)
        cnt = int(m.sum())
        rate = float((fail_mask & m).sum()) / cnt if cnt > 0 else 0.0
        edge_hot.append(1 if rate >= max(0.28, fail_rate * 1.4) else 0)
    edge_coverage_16 = float(sum(edge_hot)) / 16.0
    # Circular longest contiguous run of hot edge bins
    doubled = edge_hot + edge_hot
    best_run = 0
    cur = 0
    for v in doubled:
        if v:
            cur += 1
            best_run = max(best_run, cur)
        else:
            cur = 0
    edge_max_contiguous = min(best_run, 16) / 16.0

    # Connected component analysis on fail mask (8-connectivity)
    structure = np.ones((3, 3), dtype=int)
    labeled, n_cc = ndimage.label(fail_mask, structure=structure)
    cc_count_norm = float(n_cc) / max(float(total_fail), 1.0) if total_fail > 0 else 0.0
    if n_cc > 0 and total_fail > 0:
        sizes = np.bincount(labeled.ravel())[1:]
        largest_idx = int(np.argmax(sizes)) + 1
        largest_size = int(sizes[largest_idx - 1])
        cc_largest_ratio = float(largest_size) / float(total_fail)
        cy_cc, cx_cc = np.where(labeled == largest_idx)
        bh = max(int(cy_cc.max() - cy_cc.min()) + 1, 1)
        bw = max(int(cx_cc.max() - cx_cc.min()) + 1, 1)
        # Principal component elongation (robust to diagonal scratches)
        if largest_size >= 4:
            pts = np.stack([cx_cc.astype(np.float64), cy_cc.astype(np.float64)], axis=1)
            pts -= pts.mean(axis=0, keepdims=True)
            cov = np.cov(pts.T)
            eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))
            cc_largest_aspect = float(min(np.sqrt(eigvals[1] / eigvals[0]), 20.0)) / 20.0
        else:
            cc_largest_aspect = float(max(bh, bw) / min(bh, bw)) / 20.0
        cc_largest_fill = float(largest_size) / float(bh * bw)
    else:
        cc_largest_ratio = 0.0
        cc_largest_aspect = 0.0
        cc_largest_fill = 0.0

    if total_fail > 0:
        fail_r = rn[fail_mask]
        fail_r_mean = float(fail_r.mean())
        fail_r_std = float(fail_r.std())
        fail_xy_spread = float(
            np.sqrt(nx[fail_mask].var() + ny[fail_mask].var())
        )
    else:
        fail_r_mean = 0.0
        fail_r_std = 0.0
        fail_xy_spread = 0.0

    # Directional line projections (Hough-like scratch detector along 0, 90, 45, 135 deg)
    diam = max(float(min(h, w)), 1.0)
    line_peak_h = float(fail_mask.sum(axis=1).max()) / diam
    line_peak_v = float(fail_mask.sum(axis=0).max()) / diam
    d1_sums = [int(np.trace(fail_mask, offset=k)) for k in range(-h + 1, w)]
    flipped = np.fliplr(fail_mask)
    d2_sums = [int(np.trace(flipped, offset=k)) for k in range(-h + 1, w)]
    line_peak_d1 = float(max(d1_sums)) / diam if d1_sums else 0.0
    line_peak_d2 = float(max(d2_sums)) / diam if d2_sums else 0.0
    line_peak_max = max(line_peak_h, line_peak_v, line_peak_d1, line_peak_d2)

    # Local 3x3 neighbor clustering density among fail dies
    if total_fail > 0:
        nbr = ndimage.convolve(fail_mask.astype(np.float32), np.ones((3, 3), dtype=np.float32), mode="constant") - 1.0
        local_cluster_density = float(np.clip(nbr[fail_mask].mean() / 8.0, 0.0, 1.0))
    else:
        local_cluster_density = 0.0

    # Heuristic composite/multi-defect indicator (e.g., edge ring + center/scratch co-occurrence)
    strong_edge = rings[4] >= 0.30 and edge_coverage_16 >= 0.45
    strong_center = rings[0] >= 0.25
    strong_scratch = (cc_largest_aspect >= 0.18 and line_peak_max >= 0.25)
    strong_donut = donut_peak >= 0.25
    inner_anomaly_with_edge = strong_edge and max(rings[0], rings[1], rings[2]) >= 0.12
    active_modes = sum([strong_edge, strong_center, strong_scratch, strong_donut])
    composite_score = float(
        min(
            1.0,
            max(
                0.0,
                (active_modes - 1) * 0.5
                + (0.5 if inner_anomaly_with_edge else 0.0),
            ),
        )
    )

    vec = np.array(
        [
            fail_rate,
            rings[0],
            rings[1],
            rings[2],
            rings[3],
            rings[4],
            sector_max,
            sector_min,
            sector_std,
            sector_entropy,
            center_minus_edge,
            donut_peak,
            edge_coverage_16,
            edge_max_contiguous,
            cc_count_norm,
            cc_largest_ratio,
            cc_largest_aspect,
            cc_largest_fill,
            fail_r_mean,
            fail_r_std,
            fail_xy_spread,
            line_peak_h,
            line_peak_v,
            line_peak_d1,
            line_peak_d2,
            line_peak_max,
            local_cluster_density,
            composite_score,
        ],
        dtype=np.float32,
    )

    summary: dict[str, Any] = {
        "shape": [int(h), int(w)],
        "total_valid_dies": total_valid,
        "total_fail_dies": total_fail,
        "fail_rate": round(fail_rate, 4),
        "yield_pct": yield_pct,
        "radial_ring_fail_rates": [round(x, 4) for x in rings],
        "edge_coverage_ratio": round(edge_coverage_16, 4),
        "largest_cluster_ratio": round(cc_largest_ratio, 4),
        "scratch_line_peak": round(line_peak_max, 4),
        "composite_score": round(composite_score, 4),
    }
    return vec, summary


def render_wafer_png_base64(wafer_map: np.ndarray, size: int = 256) -> str:
    """Render a 2D wafer map into a high-contrast PNG base64 string for VLM inspection."""
    if isinstance(size, bool) or size < 1:
        raise ValueError("size must be a positive integer.")
    arr = np.asarray(wafer_map, dtype=np.uint8)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("wafer_map must be a non-empty 2D array.")
    h, w = arr.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    # 0 = dark slate background, 1 = pass (teal/green), 2 = fail (vivid red)
    rgb[arr == 0] = (15, 23, 42)
    rgb[arr == 1] = (16, 185, 129)
    rgb[arr == 2] = (239, 68, 68)
    img = Image.fromarray(rgb).resize((size, size), resample=Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
