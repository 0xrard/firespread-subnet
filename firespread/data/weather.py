"""Batched keyless Open-Meteo weather and 90m Copernicus DEM elevation fetchers."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import httpx

from firespread.config import CELL_SIZE_KM, GRID_RADIUS_KM, GRID_SIZE, OPEN_METEO_ELEVATION_URL, OPEN_METEO_FORECAST_URL
from firespread.protocol import WeatherContext


def _parse_hourly_series(payload: dict[str, Any]) -> dict[datetime, dict[str, float]]:
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    temps = hourly.get("temperature_2m") or []
    rhs = hourly.get("relative_humidity_2m") or []
    wspds = hourly.get("wind_speed_10m") or []
    wdirs = hourly.get("wind_direction_10m") or []
    clouds = hourly.get("cloud_cover") or []
    precips = hourly.get("precipitation") or []

    out: dict[datetime, dict[str, float]] = {}
    for i, ts in enumerate(times):
        dt = datetime.strptime(ts, "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
        out[dt] = {
            "temp": float(temps[i] if i < len(temps) and temps[i] is not None else 28.0),
            "rh": float(rhs[i] if i < len(rhs) and rhs[i] is not None else 35.0),
            "wspd": float(wspds[i] if i < len(wspds) and wspds[i] is not None else 12.0),
            "wdir": float(wdirs[i] if i < len(wdirs) and wdirs[i] is not None else 0.0),
            "cloud": float(clouds[i] if i < len(clouds) and clouds[i] is not None else 0.0),
            "precip": float(precips[i] if i < len(precips) and precips[i] is not None else 0.0),
        }
    return out


def fetch_weather_batch(
    coords: list[tuple[float, float]],
    past_days: int = 8,
    forecast_days: int = 2,
    timeout_s: float = 25.0,
) -> dict[tuple[float, float], dict[datetime, dict[str, float]]]:
    """Fetch hourly weather for multiple coordinates in ONE batched Open-Meteo call."""
    if not coords:
        return {}
    unique = list(dict.fromkeys((round(la, 3), round(lo, 3)) for la, lo in coords))
    lat_str = ",".join(f"{la:.3f}" for la, _ in unique)
    lon_str = ",".join(f"{lo:.3f}" for _, lo in unique)

    params = {
        "latitude": lat_str,
        "longitude": lon_str,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,cloud_cover,precipitation",
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "UTC",
    }

    import time

    last_exc: Exception | None = None
    data = None
    for attempt in range(3):
        try:
            with httpx.Client(timeout=timeout_s, headers={"User-Agent": "FireSpread-Subnet/0.1"}) as client:
                resp = client.get(OPEN_METEO_FORECAST_URL, params=params)
                resp.raise_for_status()
                data = resp.json()
                break
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    if data is None:
        raise RuntimeError(f"Open-Meteo weather fetch failed after 3 attempts: {last_exc}") from last_exc

    items = data if isinstance(data, list) else [data]
    result: dict[tuple[float, float], dict[datetime, dict[str, float]]] = {}
    for coord, item in zip(unique, items):
        result[coord] = _parse_hourly_series(item)
    return result


def summarize_weather_window(
    series: dict[datetime, dict[str, float]],
    start_dt: datetime,
    end_dt: datetime,
) -> WeatherContext:
    """Aggregate meteorological vectors across [start_dt, end_dt]."""
    vals = [v for t, v in series.items() if start_dt <= t <= end_dt]
    if not vals:
        return WeatherContext(
            temp_c=30.0,
            rh_pct=30.0,
            wind_speed_kmh=14.0,
            wind_to_deg=135.0,
            ux=9.9,
            uy=-9.9,
            cloud_cover_pct=10.0,
            precip_mm=0.0,
        )

    # Meteorological wind_direction_10m is FROM direction; fire spreads TOWARD (+180 deg)
    ux = sum(math.sin(math.radians(v["wdir"] + 180.0)) * v["wspd"] for v in vals) / len(vals)
    uy = sum(math.cos(math.radians(v["wdir"] + 180.0)) * v["wspd"] for v in vals) / len(vals)
    wspd = math.hypot(ux, uy)
    wind_to_deg = (math.degrees(math.atan2(ux, uy)) + 360.0) % 360.0

    return WeatherContext(
        temp_c=sum(v["temp"] for v in vals) / len(vals),
        rh_pct=sum(v["rh"] for v in vals) / len(vals),
        wind_speed_kmh=wspd,
        wind_to_deg=wind_to_deg,
        ux=ux,
        uy=uy,
        cloud_cover_pct=sum(v["cloud"] for v in vals) / len(vals),
        precip_mm=sum(v["precip"] for v in vals),
    )


def fetch_elevation_grid(
    center_lat: float,
    center_lon: float,
    grid_size: int = GRID_SIZE,
    cell_size_km: float = CELL_SIZE_KM,
    timeout_s: float = 15.0,
) -> list[list[float]]:
    """Fetch a 5x5 Copernicus 90m DEM coarse grid in 1 API call and bilinearly interpolate to 21x21."""
    coarse_n = 5
    radius_km = (grid_size // 2) * cell_size_km
    cos_lat = max(0.1, math.cos(math.radians(center_lat)))

    lats: list[float] = []
    lons: list[float] = []
    for gy in range(coarse_n):
        dy_km = -radius_km + (2.0 * radius_km * gy / (coarse_n - 1))
        for gx in range(coarse_n):
            dx_km = -radius_km + (2.0 * radius_km * gx / (coarse_n - 1))
            lats.append(center_lat + dy_km / 111.32)
            lons.append(center_lon + dx_km / (111.32 * cos_lat))

    try:
        with httpx.Client(timeout=timeout_s, headers={"User-Agent": "FireSpread-Subnet/0.1"}) as client:
            resp = client.get(
                OPEN_METEO_ELEVATION_URL,
                params={
                    "latitude": ",".join(f"{v:.4f}" for v in lats),
                    "longitude": ",".join(f"{v:.4f}" for v in lons),
                },
            )
            resp.raise_for_status()
            elevs = resp.json().get("elevation") or [0.0] * (coarse_n * coarse_n)
    except Exception:
        elevs = [0.0] * (coarse_n * coarse_n)

    coarse = [
        [float(elevs[r * coarse_n + c]) for c in range(coarse_n)]
        for r in range(coarse_n)
    ]

    # Bilinear interpolation to grid_size x grid_size
    out: list[list[float]] = []
    for y in range(grid_size):
        fy = y * (coarse_n - 1) / (grid_size - 1)
        y0 = min(int(fy), coarse_n - 2)
        ty = fy - y0
        row: list[float] = []
        for x in range(grid_size):
            fx = x * (coarse_n - 1) / (grid_size - 1)
            x0 = min(int(fx), coarse_n - 2)
            tx = fx - x0
            v00 = coarse[y0][x0]
            v10 = coarse[y0][x0 + 1]
            v01 = coarse[y0 + 1][x0]
            v11 = coarse[y0 + 1][x0 + 1]
            v = (1 - tx) * (1 - ty) * v00 + tx * (1 - ty) * v10 + (1 - tx) * ty * v01 + tx * ty * v11
            row.append(round(v, 1))
        out.append(row)
    return out
