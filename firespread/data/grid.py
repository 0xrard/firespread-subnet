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
    elevation_grid: list[list[float]] | None,
    fire_grid_t0: list[list[float]],
) -> np.ndarray:
    """Boolean mask of physically burnable land cells (blocks ocean/water where DEM == 0 m).

    If `elevation_grid` is missing, malformed, or all <= 0.0 (e.g. synthetic flat test fixtures
    with no DEM data), returns all-True so unit tests and fallback paths remain unaffected.
    """
    g0 = np.asarray(fire_grid_t0, dtype=np.float64)
    if not elevation_grid:
        return np.ones_like(g0, dtype=bool)
    try:
        elev = np.asarray(elevation_grid, dtype=np.float64)
    except Exception:
        return np.ones_like(g0, dtype=bool)
    if elev.shape != g0.shape or not np.all(np.isfinite(elev)) or float(np.max(elev)) <= 0.0:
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
    raw_frp = challenge.frp_grid_t0
    if raw_frp and len(raw_frp) == n and all(len(row) == n for row in raw_frp):
        frp0 = raw_frp
    else:
        frp0 = [[float(g0[y][x]) * 40.0 for x in range(n)] for y in range(n)]
    raw_elev = challenge.elevation_grid
    if raw_elev and len(raw_elev) == n and all(len(row) == n for row in raw_elev):
        elev = raw_elev
    else:
        elev = [[100.0] * n for _ in range(n)]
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
    """Build a 26-feature spatiotemporal, fire-decay, VPD/soil & Sentinel-2 fuel matrix for ML miners.

    Extends the 12 core physical features with:
      13. diurnal_t1: T1-aligned solar heat curve peaking at 14:30 local solar time (+ flare / - night decay)
      14. downwind_wind_vpd: non-linear interaction max(downwind, 0) * wind_speed * vpd_norm
      15. diurnal_front: T1 diurnal heating/cooling weighted by proximity to the active fire front
      16. is_front_edge: unburned cell immediately adjacent (<= 1.5 km) to an active burning pixel
      17. gaussian_proximity: smooth nearest-pixel radial kernel exp(-d^2 / 4.5)
      18. core_persistence: dense fire-core persistence indicator (isolated embers burn out faster)
      19. antecedent_fuel_wetness: log1p(antecedent_rain_72h_mm) / 3.0 fuel-moisture damper
      20. log_multi_source_heat: FRP-weighted multi-source thermal pressure across all T0 burning pixels
      21. diurnal_delta: 0.5 * (diurnal_t1 - diurnal_t0) warming/cooling transition indicator
      22. vpd_norm: atmospheric Vapour Pressure Deficit (observed kPa or Magnus-Tetens) / 3.0
      23. soil_dryness: shallow 0-7cm soil dryness (observed or antecedent-rain exponential proxy)
      24. fuel_load: Sentinel-2 10m Land Cover burnable fuel index [0..1] (neutral 0.85 fallback)
      25. frp_intensity_centered: radiative intensity vs 35 MW reference (0 when frp_grid_t0 is absent/zero)
      26. ember_decay: g0 / (1 + nbr1) burnout pressure on isolated burning pixels
    """
    from datetime import datetime

    base = extract_cell_features(challenge)
    n = challenge.grid_size
    g0_mat = np.asarray(challenge.fire_grid_t0, dtype=np.float64)
    has_frp = bool(challenge.frp_grid_t0 and len(challenge.frp_grid_t0) == n)
    if has_frp:
        frp_mat = np.asarray(challenge.frp_grid_t0, dtype=np.float64)
        has_frp = float(np.max(frp_mat)) > 0.0
    else:
        frp_mat = g0_mat * 40.0

    # T1-aligned solar heat & transition delta (NASA VIIRS/MODIS detects fire radiance AT T1!)
    try:
        t0 = datetime.fromisoformat(challenge.t0_utc.replace("Z", "+00:00"))
        t0_sol = (t0.hour + t0.minute / 60.0 + challenge.center_lon / 15.0) % 24.0
        t1_sol = (t0_sol + float(challenge.horizon_hours)) % 24.0
        diur_t0 = math.cos(math.radians((t0_sol - 14.5) * 15.0))
        diur_t1 = math.cos(math.radians((t1_sol - 14.5) * 15.0))
        diur_delta = 0.5 * (diur_t1 - diur_t0)
    except Exception:
        diur_t1 = 0.0
        diur_delta = 0.0

    wx = challenge.weather
    obs_vpd = getattr(wx, "vpd_kpa", None)
    if obs_vpd is not None and math.isfinite(float(obs_vpd)):
        vpd_kpa = max(0.0, float(obs_vpd))
    else:
        # Magnus-Tetens physical saturation vapour pressure deficit (kPa) from (T, RH)
        es = 0.6108 * math.exp((17.27 * float(wx.temp_c)) / max(1.0, float(wx.temp_c) + 237.3))
        vpd_kpa = max(0.0, es * (1.0 - min(100.0, max(0.0, float(wx.rh_pct))) / 100.0))
    vpd_norm = min(1.5, vpd_kpa / 3.0)

    rain_72h = float(getattr(wx, "antecedent_rain_72h_mm", 0.0) or 0.0)
    obs_soil = getattr(wx, "soil_moisture", None)
    if obs_soil is not None and math.isfinite(float(obs_soil)):
        soil_dry = float(np.clip(1.0 - float(obs_soil) / 0.45, 0.0, 1.0))
    else:
        soil_dry = math.exp(-0.04 * max(0.0, rain_72h))

    # Multi-source FRP-weighted radial thermal pressure
    yy, xx = np.mgrid[0:n, 0:n]
    ys, xs = np.where(g0_mat > 0.0)
    heat = np.zeros((n, n), dtype=np.float64)
    log_ref_frp = math.log1p(40.0)
    inv_2sig2 = 1.0 / (2.0 * 1.50 * 1.50)
    for fy, fx in zip(ys, xs):
        d2 = (yy - fy) ** 2 + (xx - fx) ** 2
        if has_frp:
            fw = float(
                np.clip(
                    1.0 + 0.10 * (math.log1p(max(0.0, float(frp_mat[fy, fx]))) - log_ref_frp),
                    0.78,
                    1.32,
                )
            )
        else:
            fw = 1.0
        heat += fw * np.exp(-d2 * inv_2sig2)
    log_heat = np.log1p(heat).reshape(-1)

    raw_fuel = getattr(challenge, "fuel_grid", None)
    if raw_fuel is not None and len(raw_fuel) == n:
        fuel_arr = np.clip(np.asarray(raw_fuel, dtype=np.float64), 0.0, 1.0).reshape(-1)
    else:
        fuel_arr = np.full(n * n, 0.85, dtype=np.float64)

    g0 = base[:, 0]
    min_d = base[:, 1]
    inv_d = base[:, 2]
    nbr1 = base[:, 3]
    nbr3 = base[:, 4]
    dw = base[:, 5]
    wspd = base[:, 8]
    log_frp = base[:, 10]

    diur_t1_col = np.full_like(min_d, diur_t1)
    diur_delta_col = np.full_like(min_d, diur_delta)
    vpd_col = np.full_like(min_d, vpd_norm)
    soil_col = np.full_like(min_d, soil_dry)
    fuel_wetness = np.full_like(min_d, min(1.5, math.log1p(max(0.0, rain_72h)) / 3.0))
    dw_pos = np.maximum(dw, 0.0)
    downwind_wind_vpd = dw_pos * wspd * vpd_col
    diurnal_front = diur_t1_col * inv_d
    is_front_edge = (1.0 - g0) * (nbr1 > 0).astype(np.float64)
    gauss_prox = np.exp(-(min_d ** 2) / 4.5)
    core_persistence = g0 * np.minimum(nbr3 / 10.0, 1.0)
    frp_centered = (
        np.where(log_frp > 0.0, log_frp - math.log1p(35.0) / 5.0, 0.0)
        if has_frp
        else np.zeros_like(log_frp)
    )
    ember_decay = g0 * (1.0 / (1.0 + nbr1))

    extra = np.column_stack(
        [
            diur_t1_col,
            downwind_wind_vpd,
            diurnal_front,
            is_front_edge,
            gauss_prox,
            core_persistence,
            fuel_wetness,
            log_heat,
            diur_delta_col,
            vpd_col,
            soil_col,
            fuel_arr,
            frp_centered,
            ember_decay,
        ]
    )
    return np.hstack([base, extra])


