"""Local 21x21 1km grid projection, ROI masks, and spatiotemporal feature engineering."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from firespread.config import CELL_SIZE_KM, GRID_RADIUS_KM, GRID_SIZE, SCORING_ROI_KM
from firespread.data.firms import FireDetection, km_offsets
from firespread.protocol import FireChallenge


FEATURE_NAMES = (
    "is_burning_t0",
    "min_dist_km",
    "inv_dist",
    "nbr_1_5km",
    "nbr_3km",
    "downwind_score",
    "crosswind_score",
    "upslope_score",
    "wind_speed_kmh",
    "dryness_index",
    "log_local_frp",
    "horizon_hours",
)


def detections_to_grids(
    detections: Iterable[FireDetection],
    center_lat: float,
    center_lon: float,
    grid_size: int = GRID_SIZE,
    cell_size_km: float = CELL_SIZE_KM,
) -> tuple[list[list[float]], list[list[float]]]:
    """Rasterize VIIRS detections onto a local (grid_size x grid_size) fire mask and max-FRP grid."""
    radius = grid_size // 2
    fire_grid = [[0.0] * grid_size for _ in range(grid_size)]
    frp_grid = [[0.0] * grid_size for _ in range(grid_size)]

    for d in detections:
        dx, dy = km_offsets(d.lat, d.lon, center_lat, center_lon)
        gx = int(round(dx / cell_size_km)) + radius
        gy = int(round(dy / cell_size_km)) + radius
        if 0 <= gx < grid_size and 0 <= gy < grid_size:
            fire_grid[gy][gx] = 1.0
            if d.frp > frp_grid[gy][gx]:
                frp_grid[gy][gx] = round(d.frp, 2)
    return fire_grid, frp_grid


def detections_cell_anchors(
    detections: Iterable[FireDetection],
    center_lat: float,
    center_lon: float,
    grid_size: int = GRID_SIZE,
    cell_size_km: float = CELL_SIZE_KM,
) -> dict[str, list[float]]:
    """Map each burning grid cell 'x,y' to the exact raw [lat, lon] of its strongest NASA VIIRS hotspot.

    Eliminates up to ±500 m grid-quantization drift when opening coastal hotspots in Google Maps.
    """
    radius = grid_size // 2
    best: dict[str, tuple[float, float, float]] = {}
    for d in detections:
        dx, dy = km_offsets(d.lat, d.lon, center_lat, center_lon)
        gx = int(round(dx / cell_size_km)) + radius
        gy = int(round(dy / cell_size_km)) + radius
        if 0 <= gx < grid_size and 0 <= gy < grid_size:
            key = f"{gx},{gy}"
            prev = best.get(key)
            if prev is None or d.frp > prev[0]:
                best[key] = (d.frp, round(d.lat, 5), round(d.lon, 5))
    return {k: [lat, lon] for k, (_, lat, lon) in best.items()}


def compute_roi_mask(
    fire_grid_t0: list[list[float]],
    roi_km: float = SCORING_ROI_KM,
    cell_size_km: float = CELL_SIZE_KM,
) -> np.ndarray:
    """Boolean mask of cells within `roi_km` of any T0 burning cell."""
    n = len(fire_grid_t0)
    fire_cells = [(x, y) for y in range(n) for x in range(n) if fire_grid_t0[y][x] > 0.0]
    mask = np.zeros((n, n), dtype=bool)
    if not fire_cells:
        return mask

    r_cells = roi_km / cell_size_km
    for y in range(n):
        for x in range(n):
            for fx, fy in fire_cells:
                if math.hypot(x - fx, y - fy) <= r_cells:
                    mask[y, x] = True
                    break
    return mask


def compute_land_mask(
    elevation_grid: list[list[float]],
    fire_grid_t0: list[list[float]],
) -> np.ndarray:
    """Boolean mask of physically burnable land cells (blocks ocean/water where DEM == 0 m).

    If `elevation_grid` is all <= 0.0 (e.g. synthetic flat test fixtures with no DEM data),
    returns all-True so unit tests remain unaffected.
    """
    elev = np.asarray(elevation_grid, dtype=np.float64)
    g0 = np.asarray(fire_grid_t0, dtype=np.float64)
    if elev.size == 0 or float(np.max(elev)) <= 0.0:
        return np.ones_like(g0, dtype=bool)
    return (elev > 0.0) | (g0 > 0.0)


def apply_land_mask(probs: np.ndarray, challenge: FireChallenge) -> np.ndarray:
    """Zero out spread probability on ocean / non-burnable water cells."""
    land = compute_land_mask(challenge.elevation_grid, challenge.fire_grid_t0)
    return np.where(land, probs, 0.0)


def extract_cell_features(challenge: FireChallenge) -> np.ndarray:
    """Build a (grid_size * grid_size, 12) feature matrix for a FireChallenge."""
    n = challenge.grid_size
    g0 = challenge.fire_grid_t0
    frp0 = challenge.frp_grid_t0
    elev = challenge.elevation_grid
    wx = challenge.weather

    fire_cells = [
        (x, y, frp0[y][x], elev[y][x])
        for y in range(n)
        for x in range(n)
        if g0[y][x] > 0.0
    ]

    w_norm = max(wx.wind_speed_kmh, 0.1)
    wx_dir_x = wx.ux / w_norm
    wx_dir_y = wx.uy / w_norm
    dryness = max(0.0, (wx.temp_c - 12.0) / 30.0) * max(0.1, (100.0 - wx.rh_pct) / 85.0)
    if wx.precip_mm > 0.5:
        dryness *= max(0.15, 1.0 - 0.15 * wx.precip_mm)

    X = np.zeros((n * n, len(FEATURE_NAMES)), dtype=np.float64)

    for y in range(n):
        for x in range(n):
            idx = y * n + x
            min_d = 15.0
            nbr_1 = 0.0
            nbr_3 = 0.0
            best_downwind = -1.0
            best_crosswind = 0.0
            best_upslope = 0.0
            local_frp = 0.0
            cell_elev = elev[y][x]

            for fx, fy, fval, felev in fire_cells:
                dx = (x - fx) * challenge.cell_size_km
                dy = (y - fy) * challenge.cell_size_km
                d = math.hypot(dx, dy)
                if d < min_d:
                    min_d = d
                if d <= 1.5:
                    nbr_1 += 1.0
                    if fval > local_frp:
                        local_frp = fval
                if d <= 3.0:
                    nbr_3 += 1.0
                if 0.1 < d <= 6.5:
                    cos_w = (dx * wx_dir_x + dy * wx_dir_y) / d
                    sin_w = abs(dx * (-wx_dir_y) + dy * wx_dir_x) / d
                    dw = cos_w / (1.0 + 0.45 * d)
                    if dw > best_downwind:
                        best_downwind = dw
                        best_crosswind = sin_w / (1.0 + 0.45 * d)
                    # Fire accelerates uphill (positive elevation gain from fire cell to target cell)
                    slope_grad = (cell_elev - felev) / (d * 1000.0)
                    us = max(-0.25, min(0.45, slope_grad)) / (1.0 + 0.4 * d)
                    if us > best_upslope:
                        best_upslope = us

            X[idx] = [
                g0[y][x],
                min_d,
                1.0 / (1.0 + min_d),
                min(nbr_1, 8.0),
                min(nbr_3, 20.0),
                max(best_downwind, -1.0),
                best_crosswind,
                best_upslope,
                wx.wind_speed_kmh / 30.0,
                dryness,
                math.log1p(local_frp) / 5.0,
                challenge.horizon_hours / 12.0,
            ]

    return X


def extract_enriched_features(challenge: FireChallenge) -> np.ndarray:
    """Build a 19-feature spatiotemporal matrix for tree-based ML miners (zero extra API calls).

    Extends the 12 core physical features with:
      13. diurnal_solar_heat: cosine solar-hour curve peaking at 14:30 local solar time
      14. downwind_wind_dryness: non-linear interaction max(downwind, 0) * wind_speed * dryness
      15. diurnal_front_boost: daytime heat surge weighted by proximity to the active fire front
      16. is_front_edge: unburned cell immediately adjacent (<= 1.5 km) to an active burning pixel
      17. gaussian_proximity: smooth radial diffusion kernel exp(-d^2 / 4.5)
      18. core_persistence: dense fire-core persistence indicator (isolated embers burn out faster)
      19. antecedent_fuel_wetness: log1p(antecedent_rain_72h_mm) / 3.0 fuel-moisture damper
    """
    from datetime import datetime

    base = extract_cell_features(challenge)
    try:
        t0 = datetime.fromisoformat(challenge.t0_utc.replace("Z", "+00:00"))
        mid_utc_h = (t0.hour + t0.minute / 60.0 + challenge.horizon_hours * 0.5) % 24.0
        local_solar_h = (mid_utc_h + challenge.center_lon / 15.0) % 24.0
        diurnal = math.cos(math.radians((local_solar_h - 14.5) * 15.0))
    except Exception:
        diurnal = 0.0

    g0 = base[:, 0]
    min_d = base[:, 1]
    inv_d = base[:, 2]
    nbr1 = base[:, 3]
    nbr3 = base[:, 4]
    dw = base[:, 5]
    wspd = base[:, 8]
    dry = base[:, 9]

    dw_pos = np.maximum(dw, 0.0)
    downwind_wind_dry = dw_pos * wspd * dry
    diurnal_col = np.full_like(min_d, diurnal)
    diurnal_front = diurnal_col * inv_d
    is_front_edge = (1.0 - g0) * (nbr1 > 0).astype(np.float64)
    gauss_prox = np.exp(-(min_d ** 2) / 4.5)
    core_persistence = g0 * np.minimum(nbr3 / 10.0, 1.0)
    rain_72h = float(getattr(challenge.weather, "antecedent_rain_72h_mm", 0.0) or 0.0)
    fuel_wetness = np.full_like(min_d, min(1.5, math.log1p(max(0.0, rain_72h)) / 3.0))

    extra = np.column_stack(
        [
            diurnal_col,
            downwind_wind_dry,
            diurnal_front,
            is_front_edge,
            gauss_prox,
            core_persistence,
            fuel_wetness,
        ]
    )
    return np.hstack([base, extra])

