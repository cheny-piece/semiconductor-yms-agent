from __future__ import annotations

import numpy as np


def _wafer_disk(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ys, xs = np.indices((size, size))
    c = (size - 1) / 2.0
    ny = (ys - c) / c
    nx = (xs - c) / c
    r = np.sqrt(nx * nx + ny * ny)
    theta = np.arctan2(ny, nx)
    disk = r <= 0.98
    return disk, nx, ny, r, theta  # type: ignore[return-value]


def _apply_pattern(
    grid: np.ndarray,
    disk: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    r: np.ndarray,
    theta: np.ndarray,
    pattern: str,
    rng: np.random.Generator,
) -> None:
    if pattern == "none":
        noise = rng.random(grid.shape) < rng.uniform(0.005, 0.025)
        grid[disk & noise] = 2
    elif pattern == "Center":
        cx = rng.uniform(-0.12, 0.12)
        cy = rng.uniform(-0.12, 0.12)
        rad = rng.uniform(0.22, 0.42)
        d = np.sqrt((nx - cx) ** 2 + (ny - cy) ** 2)
        mask = disk & (d <= rad) & (rng.random(grid.shape) < rng.uniform(0.65, 0.92))
        grid[mask] = 2
    elif pattern == "Donut":
        r_in = rng.uniform(0.24, 0.40)
        r_out = r_in + rng.uniform(0.18, 0.30)
        mask = disk & (r >= r_in) & (r <= r_out) & (rng.random(grid.shape) < rng.uniform(0.55, 0.88))
        grid[mask] = 2
    elif pattern == "Edge-Ring":
        r_in = rng.uniform(0.74, 0.85)
        mask = disk & (r >= r_in) & (rng.random(grid.shape) < rng.uniform(0.60, 0.92))
        grid[mask] = 2
    elif pattern == "Edge-Loc":
        ang0 = rng.uniform(-np.pi, np.pi)
        span = rng.uniform(0.45, 1.15)
        diff = np.abs(np.arctan2(np.sin(theta - ang0), np.cos(theta - ang0)))
        r_in = rng.uniform(0.62, 0.78)
        mask = disk & (r >= r_in) & (diff <= span / 2.0) & (rng.random(grid.shape) < rng.uniform(0.60, 0.90))
        grid[mask] = 2
    elif pattern == "Loc":
        ang = rng.uniform(-np.pi, np.pi)
        dist = rng.uniform(0.25, 0.60)
        cx, cy = dist * np.cos(ang), dist * np.sin(ang)
        rx = rng.uniform(0.16, 0.30)
        ry = rng.uniform(0.16, 0.30)
        d = ((nx - cx) / rx) ** 2 + ((ny - cy) / ry) ** 2
        mask = disk & (d <= 1.0) & (rng.random(grid.shape) < rng.uniform(0.62, 0.90))
        grid[mask] = 2
    elif pattern == "Near-full":
        mask = disk & (rng.random(grid.shape) < rng.uniform(0.65, 0.90))
        grid[mask] = 2
    elif pattern == "Random":
        mask = disk & (rng.random(grid.shape) < rng.uniform(0.14, 0.35))
        grid[mask] = 2
    elif pattern == "Scratch":
        # Thin curved or straight line across wafer
        ang = rng.uniform(0, np.pi)
        offset = rng.uniform(-0.45, 0.45)
        proj = nx * np.cos(ang) + ny * np.sin(ang)
        along = -nx * np.sin(ang) + ny * np.cos(ang)
        start = rng.uniform(-0.85, -0.15)
        end = rng.uniform(0.25, 0.90)
        width = rng.uniform(0.045, 0.085)
        curve = rng.uniform(-0.18, 0.18) * (along ** 2)
        mask = disk & (np.abs(proj - offset - curve) <= width) & (along >= start) & (along <= end)
        mask = mask & (rng.random(grid.shape) < rng.uniform(0.75, 0.96))
        grid[mask] = 2
    else:
        raise ValueError(f"Unknown defect pattern: {pattern}")


def generate_synthetic_wafer(
    pattern: str,
    rng: np.random.Generator,
    size: int = 32,
    secondary_pattern: str | None = None,
) -> np.ndarray:
    """Generate a WM-811K-style 2D wafer map (0=blank, 1=pass, 2=fail)."""
    ys, xs = np.indices((size, size))
    c = (size - 1) / 2.0
    ny = (ys - c) / c
    nx = (xs - c) / c
    r = np.sqrt(nx * nx + ny * ny)
    theta = np.arctan2(ny, nx)
    disk = r <= 0.98

    grid = np.zeros((size, size), dtype=np.uint8)
    grid[disk] = 1

    # Mild background random defect noise
    bg_noise = rng.random(grid.shape) < rng.uniform(0.008, 0.025)
    grid[disk & bg_noise] = 2

    _apply_pattern(grid, disk, nx, ny, r, theta, pattern, rng)
    if secondary_pattern:
        _apply_pattern(grid, disk, nx, ny, r, theta, secondary_pattern, rng)
    return grid
