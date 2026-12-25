"""Batched keyless Open-Meteo weather and 90m Copernicus DEM elevation fetchers."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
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

    import json
    import time
    from pathlib import Path

    cache_path = Path(__file__).resolve().parent.parent.parent / "data" / "cache" / "weather_cache.json"
    cache_key = f"{lat_str}|{lon_str}|{past_days}|{forecast_days}"
    stale_data: Any = None
    try:
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            entry = cached.get(cache_key)
            if entry:
                age_s = time.time() - float(entry.get("ts", 0))
                if age_s < 1800:
                    data = entry["data"]
                    items = data if isinstance(data, list) else [data]
                    return {coord: _parse_hourly_series(item) for coord, item in zip(unique, items)}
                if age_s < 21600:
                    stale_data = entry["data"]
    except Exception:
        pass

    last_exc: Exception | None = None
    data = None
    for attempt in range(3):
        try:
            with httpx.Client(timeout=timeout_s, headers={"User-Agent": "FireSpread-Subnet/0.1"}) as client:
                resp = client.get(OPEN_METEO_FORECAST_URL, params=params)
                if resp.status_code == 429 and attempt < 2:
                    time.sleep(6 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    if data is None:
        if stale_data is not None:
            data = stale_data
        else:
            raise RuntimeError(f"Open-Meteo weather fetch failed after retries: {last_exc}") from last_exc

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        existing[cache_key] = {"ts": time.time(), "data": data}
        cache_path.write_text(json.dumps(existing), encoding="utf-8")
    except Exception:
        pass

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


def _deg_to_compass(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[int(((deg + 22.5) % 360.0) // 45.0)]


def _angle_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


def build_hourly_fire_outlook(
    series: dict[datetime, dict[str, float]],
    now_utc: datetime,
    horizon_hours: int = 24,
    step_hours: int = 3,
) -> dict[str, Any]:
    """Build a 24h fire-weather timeline with Rain Relief & Wind-Shift alerts from Open-Meteo hourly data."""
    base_dt = now_utc.replace(minute=0, second=0, microsecond=0)
    hourly_pts: list[tuple[int, datetime, dict[str, float]]] = []
    for h in range(horizon_hours + 1):
        t = base_dt + timedelta(hours=h)
        if t in series:
            hourly_pts.append((h, t, series[t]))

    if not hourly_pts:
        return {
            "rain_total_24h_mm": 0.0,
            "first_rain_in_hours": None,
            "rain_relief_level": "DRY",
            "rain_relief_text": "Weather timeline unavailable for this location.",
            "wind_shift_alert": {"detected": False, "summary": "No wind shift data"},
            "max_temp_24h_c": 0.0,
            "min_rh_24h_pct": 0.0,
            "max_wind_24h_kmh": 0.0,
            "steps": [],
        }

    # Aggregate 24h totals & extremes across EVERY hour (so brief storms aren't missed)
    rain_24h = sum(v["precip"] for h, _, v in hourly_pts if h < horizon_hours)
    first_rain_h = next((h for h, _, v in hourly_pts if h < horizon_hours and v["precip"] >= 0.2), None)
    max_temp = max(v["temp"] for _, _, v in hourly_pts)
    min_rh = min(v["rh"] for _, _, v in hourly_pts)
    max_wind = max(v["wspd"] for _, _, v in hourly_pts)

    if rain_24h >= 5.0:
        relief_level = "SUPPRESSION_LIKELY"
        when = "now" if first_rain_h == 0 else f"in ~{first_rain_h}h"
        relief_text = f"Rain {when} ({rain_24h:.1f} mm / 24h) — natural fire dampening likely."
    elif rain_24h >= 1.0:
        relief_level = "LIGHT_DAMPENING"
        when = "now" if first_rain_h == 0 else f"in ~{first_rain_h}h"
        relief_text = f"Light rain {when} ({rain_24h:.1f} mm / 24h) — may slow surface spread."
    elif rain_24h >= 0.2:
        relief_level = "TRACE"
        when = "now" if first_rain_h == 0 else f"in ~{first_rain_h}h"
        relief_text = f"Trace showers {when} ({rain_24h:.1f} mm) — unlikely to suppress fire."
    else:
        relief_level = "DRY"
        relief_text = "0.0 mm rain forecast next 24h — dry conditions persist (no natural suppression)."

    # Detect sharp wind-direction shift (>= 60 deg with wind >= 10 km/h)
    base_push_deg = (hourly_pts[0][2]["wdir"] + 180.0) % 360.0
    base_compass = _deg_to_compass(base_push_deg)
    shift_info: dict[str, Any] = {
        "detected": False,
        "at_hour": None,
        "from_compass": base_compass,
        "to_compass": base_compass,
        "speed_kmh": round(hourly_pts[0][2]["wspd"], 1),
        "summary": f"Steady {base_compass} fire push next 24h (peak {max_wind:.0f} km/h)",
    }
    for h, _, v in hourly_pts[1:]:
        if h > horizon_hours or v["wspd"] < 10.0:
            continue
        push_deg = (v["wdir"] + 180.0) % 360.0
        if _angle_diff_deg(base_push_deg, push_deg) >= 60.0:
            to_compass = _deg_to_compass(push_deg)
            shift_info = {
                "detected": True,
                "at_hour": h,
                "from_compass": base_compass,
                "to_compass": to_compass,
                "speed_kmh": round(v["wspd"], 1),
                "summary": f"Wind shift {base_compass} → {to_compass} in ~{h}h ({v['wspd']:.0f} km/h) — spread flank may change",
            }
            break

    # Build 3-hour summary buckets (+0h, +3h, ..., +21h)
    steps: list[dict[str, Any]] = []
    by_hour = {h: (t, v) for h, t, v in hourly_pts}
    for offset in range(0, horizon_hours, step_hours):
        bucket = [by_hour[h] for h in range(offset, offset + step_hours) if h in by_hour]
        if not bucket:
            continue
        t0_bucket = bucket[0][0]
        vals = [v for _, v in bucket]
        ux = sum(math.sin(math.radians(v["wdir"] + 180.0)) * v["wspd"] for v in vals) / len(vals)
        uy = sum(math.cos(math.radians(v["wdir"] + 180.0)) * v["wspd"] for v in vals) / len(vals)
        push_deg = (math.degrees(math.atan2(ux, uy)) + 360.0) % 360.0
        steps.append(
            {
                "offset_h": offset,
                "utc_iso": t0_bucket.isoformat(),
                "temp_c": round(sum(v["temp"] for v in vals) / len(vals), 1),
                "rh_pct": round(sum(v["rh"] for v in vals) / len(vals), 0),
                "wind_speed_kmh": round(math.hypot(ux, uy), 1),
                "wind_to_deg": round(push_deg, 0),
                "precip_3h_mm": round(sum(v["precip"] for v in vals), 2),
                "cloud_cover_pct": round(sum(v["cloud"] for v in vals) / len(vals), 0),
            }
        )

    return {
        "rain_total_24h_mm": round(rain_24h, 2),
        "first_rain_in_hours": first_rain_h,
        "rain_relief_level": relief_level,
        "rain_relief_text": relief_text,
        "wind_shift_alert": shift_info,
        "max_temp_24h_c": round(max_temp, 1),
        "min_rh_24h_pct": round(min_rh, 0),
        "max_wind_24h_kmh": round(max_wind, 1),
        "steps": steps,
    }


def _load_elev_cache() -> dict[str, list[list[float]]]:
    import json
    from pathlib import Path

    cache_path = Path(__file__).resolve().parent.parent.parent / "data" / "cache" / "elev_cache.json"
    try:
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _save_elev_cache(cache: dict[str, list[list[float]]]) -> None:
    import json
    from pathlib import Path

    cache_path = Path(__file__).resolve().parent.parent.parent / "data" / "cache" / "elev_cache.json"
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    except Exception:
        pass


_ELEV_MEM_CACHE: dict[str, list[list[float]]] = {}


def fetch_elevation_grid(
    center_lat: float,
    center_lon: float,
    grid_size: int = GRID_SIZE,
    cell_size_km: float = CELL_SIZE_KM,
    timeout_s: float = 8.0,
    fire_grid_t0: list[list[float]] | None = None,
) -> list[list[float]]:
    """Fetch exact Copernicus 90m DEM elevation at 1 km resolution around active fire cells.

    Samples every 1 km cell within <=6 km of any T0 burning cell (typically 70-120 cells = 1-2 fast
    Open-Meteo Elevation calls). Ocean / bay cells return 0.0 m; land returns > 0.0 m.
    Cells outside the active fire zone default to 10.0 m (generic land) and are suppressed by distance.
    """
    if not _ELEV_MEM_CACHE:
        _ELEV_MEM_CACHE.update(_load_elev_cache())

    cache_key = f"{center_lat:.2f},{center_lon:.2f},{grid_size}"
    if cache_key in _ELEV_MEM_CACHE:
        return _ELEV_MEM_CACHE[cache_key]

    radius = grid_size // 2
    cos_lat = max(0.1, math.cos(math.radians(center_lat)))

    # Select exact 1 km cells to query (within 6.2 km of T0 hotspots, or inner 9x9 if no T0 grid given)
    query_coords: list[tuple[int, int, float, float]] = []
    fire_cells = (
        [(fx, fy) for fy in range(grid_size) for fx in range(grid_size) if fire_grid_t0[fy][fx] > 0.0]
        if fire_grid_t0 is not None
        else [(radius, radius)]
    )
    if not fire_cells:
        fire_cells = [(radius, radius)]

    for y in range(grid_size):
        dy_km = (y - radius) * cell_size_km
        lat = center_lat + dy_km / 111.32
        for x in range(grid_size):
            if min(math.hypot(x - fx, y - fy) for fx, fy in fire_cells) <= 6.2:
                dx_km = (x - radius) * cell_size_km
                lon = center_lon + dx_km / (111.32 * cos_lat)
                query_coords.append((x, y, lat, lon))

    # Cap at 100 closest points so EVERY cluster finishes in 1 single fast HTTP request
    if len(query_coords) > 100:
        query_coords.sort(key=lambda item: min(math.hypot(item[0] - fx, item[1] - fy) for fx, fy in fire_cells))
        query_coords = query_coords[:100]

    out = [[10.0 for _ in range(grid_size)] for _ in range(grid_size)]
    if not query_coords:
        return out

    import time

    all_ok = False
    try:
        time.sleep(0.4)
        with httpx.Client(timeout=timeout_s, headers={"User-Agent": "FireSpread-Subnet/0.1"}) as client:
            for attempt in range(2):
                try:
                    resp = client.get(
                        OPEN_METEO_ELEVATION_URL,
                        params={
                            "latitude": ",".join(f"{lat:.4f}" for _, _, lat, _ in query_coords),
                            "longitude": ",".join(f"{lon:.4f}" for _, _, _, lon in query_coords),
                        },
                    )
                    if resp.status_code == 429 and attempt == 0:
                        time.sleep(10)
                        continue
                    resp.raise_for_status()
                    raw = resp.json().get("elevation")
                    if isinstance(raw, list) and len(raw) == len(query_coords):
                        for (x, y, _, _), val in zip(query_coords, raw):
                            out[y][x] = round(float(val) if val is not None else 0.0, 1)
                        all_ok = True
                        break
                except Exception:
                    continue
    except Exception:
        all_ok = False

    if all_ok:
        _ELEV_MEM_CACHE[cache_key] = out
        _save_elev_cache(_ELEV_MEM_CACHE)
    return out
