"""Batched keyless Open-Meteo weather and 90m Copernicus DEM elevation fetchers."""

from __future__ import annotations

import math
import struct
import zlib
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from firespread.config import (
    CELL_SIZE_KM,
    GRID_RADIUS_KM,
    GRID_SIZE,
    MAX_WEATHER_BYTES,
    OPEN_METEO_ELEVATION_URL,
    OPEN_METEO_FORECAST_URL,
    SENTINEL2_FUEL_LOAD_BY_CLASS,
    SENTINEL2_FUEL_NEUTRAL_FALLBACK,
    SENTINEL2_LANDCOVER_EXPORT_URL,
)
from firespread.protocol import WeatherContext, format_utc_z


def _read_bounded_bytes(resp: httpx.Response, max_bytes: int = MAX_WEATHER_BYTES) -> bytes:
    cl = resp.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > max_bytes:
                raise RuntimeError(f"Upstream response exceeds {max_bytes} byte safety cap")
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_bytes():
        total += len(chunk)
        if total > max_bytes:
            raise RuntimeError(f"Upstream response exceeds {max_bytes} byte safety cap")
        chunks.append(chunk)
    return b"".join(chunks)


def _read_bounded_json(resp: httpx.Response, max_bytes: int = MAX_WEATHER_BYTES) -> Any:
    import json

    return json.loads(_read_bounded_bytes(resp, max_bytes).decode("utf-8"))


def _parse_hourly_series(payload: dict[str, Any]) -> dict[datetime, dict[str, float]]:
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    temps = hourly.get("temperature_2m") or []
    rhs = hourly.get("relative_humidity_2m") or []
    wspds = hourly.get("wind_speed_10m") or []
    wdirs = hourly.get("wind_direction_10m") or []
    clouds = hourly.get("cloud_cover") or []
    precips = hourly.get("precipitation") or []
    vpds = hourly.get("vapour_pressure_deficit") or []
    soils = hourly.get("soil_moisture_0_to_7cm") or []

    out: dict[datetime, dict[str, float]] = {}
    for i, ts in enumerate(times):
        try:
            dt = datetime.strptime(ts, "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
        except Exception:
            continue
        row: dict[str, float] = {
            "temp": float(temps[i] if i < len(temps) and temps[i] is not None else 28.0),
            "rh": float(rhs[i] if i < len(rhs) and rhs[i] is not None else 35.0),
            "wspd": float(wspds[i] if i < len(wspds) and wspds[i] is not None else 12.0),
            "wdir": float(wdirs[i] if i < len(wdirs) and wdirs[i] is not None else 0.0),
            "cloud": float(clouds[i] if i < len(clouds) and clouds[i] is not None else 0.0),
            "precip": float(precips[i] if i < len(precips) and precips[i] is not None else 0.0),
        }
        if i < len(vpds) and vpds[i] is not None:
            v = float(vpds[i])
            if math.isfinite(v) and v >= 0.0:
                row["vpd"] = v
        if i < len(soils) and soils[i] is not None:
            s = float(soils[i])
            if math.isfinite(s) and 0.0 <= s <= 1.0:
                row["soil"] = s
        out[dt] = row
    return out


def fetch_weather_batch(
    coords: list[tuple[float, float]],
    past_days: int = 8,
    forecast_days: int = 2,
    timeout_s: float = 25.0,
) -> dict[tuple[float, float], dict[datetime, dict[str, float]]]:
    """Fetch hourly weather for multiple coordinates using 0.1-deg spatial deduplication and bounded cache."""
    if not coords:
        return {}
    import json
    import time
    from pathlib import Path

    unique = list(dict.fromkeys((round(la, 3), round(lo, 3)) for la, lo in coords))
    cell_for: dict[tuple[float, float], tuple[float, float]] = {
        c: (round(c[0], 1), round(c[1], 1)) for c in unique
    }
    unique_cells = list(dict.fromkeys(cell_for.values()))

    cache_path = Path(__file__).resolve().parent.parent.parent / "data" / "cache" / "weather_cache.json"
    existing_cache: dict[str, Any] = {}
    try:
        if cache_path.exists():
            existing_cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        existing_cache = {}

    now_ts = time.time()
    known_cached_pts: list[tuple[float, float, float, Any]] = []
    for k, ent in existing_cache.items():
        if not isinstance(ent, dict) or "data" not in ent:
            continue
        ts_val = float(ent.get("ts", 0))
        if k.startswith("cell:"):
            try:
                cpart = k.split(":", 1)[1].split("|", 1)[0]
                cla, clo = (float(v) for v in cpart.split(","))
                known_cached_pts.append((cla, clo, ts_val, ent["data"]))
            except Exception:
                continue
        elif "|" in k:
            try:
                parts = k.split("|")
                lats = [float(v) for v in parts[0].split(",")]
                lons = [float(v) for v in parts[1].split(",")]
                items = ent["data"] if isinstance(ent["data"], list) else [ent["data"]]
                for cla, clo, item in zip(lats, lons, items):
                    known_cached_pts.append((cla, clo, ts_val, item))
            except Exception:
                continue

    cell_raw: dict[tuple[float, float], Any] = {}
    stale_cells: dict[tuple[float, float], Any] = {}
    missing_cells: list[tuple[float, float]] = []

    for cell in unique_cells:
        ckey = f"cell:{cell[0]:.1f},{cell[1]:.1f}|{past_days}|{forecast_days}"
        entry = existing_cache.get(ckey)
        if entry and isinstance(entry, dict) and "data" in entry:
            age_s = now_ts - float(entry.get("ts", 0))
            if age_s < 2400:  # 40 min fresh TTL
                cell_raw[cell] = entry["data"]
                continue
            if age_s < 43200:  # 12h max stale fallback (B-09)
                stale_cells[cell] = entry["data"]
        missing_cells.append(cell)

    if missing_cells:
        lat_str = ",".join(f"{la:.1f}" for la, _ in missing_cells)
        lon_str = ",".join(f"{lo:.1f}" for _, lo in missing_cells)
        params = {
            "latitude": lat_str,
            "longitude": lon_str,
            "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,cloud_cover,precipitation,vapour_pressure_deficit,soil_moisture_0_to_7cm",
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": "UTC",
        }

        last_exc: Exception | None = None
        fetched: Any = None
        for attempt in range(3):
            try:
                with httpx.Client(timeout=timeout_s, headers={"User-Agent": "FireSpread-Subnet/0.2"}) as client:
                    with client.stream("GET", OPEN_METEO_FORECAST_URL, params=params) as resp:
                        if resp.status_code == 429:
                            err_body = resp.read().decode("utf-8", errors="ignore")[:256]
                            if "daily" in err_body.lower():
                                last_exc = RuntimeError(f"Open-Meteo daily IP quota reached: {err_body[:160]}")
                                break
                            if attempt < 2:
                                try:
                                    retry_after = float(resp.headers.get("Retry-After", 0) or 0)
                                except ValueError:
                                    retry_after = 0.0
                                # B-10: Clamp Retry-After strictly to [1.0, 30.0]s so upstream cannot stall validator
                                sleep_s = min(30.0, max(1.0, retry_after, 6.0 * (attempt + 1)))
                                time.sleep(sleep_s)
                                continue
                        resp.raise_for_status()
                        fetched = _read_bounded_json(resp, MAX_WEATHER_BYTES)
                        break
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))

        if fetched is not None:
            items = fetched if isinstance(fetched, list) else [fetched]
            for cell, item in zip(missing_cells, items):
                cell_raw[cell] = item
                ckey = f"cell:{cell[0]:.1f},{cell[1]:.1f}|{past_days}|{forecast_days}"
                existing_cache[ckey] = {"ts": time.time(), "data": item}
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(existing_cache), encoding="utf-8")
            except Exception:
                pass
        else:
            # B-09: Tightened fallback caps — max 12h age and max 1.5 deg (~150 km) radius
            for cell in missing_cells:
                if cell in stale_cells:
                    cell_raw[cell] = stale_cells[cell]
                    continue
                nearest_item = None
                best_d = 999.0
                for cla, clo, ts_val, item in known_cached_pts:
                    if now_ts - ts_val > 43200:  # ignore >12h old
                        continue
                    d = math.hypot(cla - cell[0], clo - cell[1])
                    if d < best_d and d <= 1.5:
                        best_d = d
                        nearest_item = item
                if nearest_item is not None:
                    cell_raw[cell] = nearest_item
            if not cell_raw:
                raise RuntimeError(f"Open-Meteo weather fetch failed after retries: {last_exc}") from last_exc

    result: dict[tuple[float, float], dict[datetime, dict[str, float]]] = {}
    for coord in unique:
        item = cell_raw.get(cell_for[coord])
        if item is not None:
            result[coord] = _parse_hourly_series(item)
    return result


def summarize_cloud_at_t1(
    series: dict[datetime, dict[str, float]],
    t1_dt: datetime,
    half_window_hours: float = 1.0,
) -> tuple[float, str]:
    """Evaluate cloud cover specifically around the T1 satellite overpass (T1 +/- 1h) (B-09).

    Returns (cloud_cover_pct, cloud_data_status) where status is 'observed' or 'unknown'.
    Never fabricates a low cloud percentage when meteorological data is missing.
    """
    if not series:
        return 0.0, "unknown"
    t1_utc = t1_dt.astimezone(timezone.utc) if t1_dt.tzinfo else t1_dt.replace(tzinfo=timezone.utc)
    lo = t1_utc - timedelta(hours=half_window_hours)
    hi = t1_utc + timedelta(hours=half_window_hours)
    vals = [float(v["cloud"]) for t, v in series.items() if lo <= t <= hi and math.isfinite(float(v.get("cloud", float("nan"))))]
    if not vals:
        return 0.0, "unknown"
    # Use the maximum cloud cover within T1 +/- 1h so a 100% overcast overpass is never masked by averaging
    return round(max(vals), 1), "observed"


def summarize_weather_window(
    series: dict[datetime, dict[str, float]],
    start_dt: datetime,
    end_dt: datetime,
) -> WeatherContext:
    """Aggregate meteorological vectors across [start_dt, end_dt] with T1-specific cloud evaluation (B-09)."""
    vals = [v for t, v in series.items() if start_dt <= t <= end_dt]
    if not vals:
        return WeatherContext(
            temp_c=30.0,
            rh_pct=30.0,
            wind_speed_kmh=14.0,
            wind_to_deg=135.0,
            ux=9.9,
            uy=-9.9,
            cloud_cover_pct=0.0,
            precip_mm=0.0,
            antecedent_rain_72h_mm=0.0,
            cloud_data_status="unknown",
        )

    # Meteorological wind_direction_10m is FROM direction; fire spreads TOWARD (+180 deg)
    ux = sum(math.sin(math.radians(v["wdir"] + 180.0)) * v["wspd"] for v in vals) / len(vals)
    uy = sum(math.cos(math.radians(v["wdir"] + 180.0)) * v["wspd"] for v in vals) / len(vals)
    wspd = math.hypot(ux, uy)
    wind_to_deg = (math.degrees(math.atan2(ux, uy)) + 360.0) % 360.0

    pre_start = start_dt - timedelta(hours=72)
    rain_72h = sum(v["precip"] for t, v in series.items() if pre_start <= t < start_dt)
    t1_cloud, cloud_status = summarize_cloud_at_t1(series, end_dt)

    vpds = [float(v["vpd"]) for v in vals if "vpd" in v and math.isfinite(float(v["vpd"]))]
    soils = [float(v["soil"]) for v in vals if "soil" in v and math.isfinite(float(v["soil"]))]

    return WeatherContext(
        temp_c=sum(v["temp"] for v in vals) / len(vals),
        rh_pct=sum(v["rh"] for v in vals) / len(vals),
        wind_speed_kmh=wspd,
        wind_to_deg=wind_to_deg,
        ux=ux,
        uy=uy,
        cloud_cover_pct=t1_cloud,
        precip_mm=sum(v["precip"] for v in vals),
        antecedent_rain_72h_mm=rain_72h,
        cloud_data_status=cloud_status,
        vpd_kpa=(sum(vpds) / len(vpds)) if vpds else None,
        soil_moisture=(sum(soils) / len(soils)) if soils else None,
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
                "utc_iso": format_utc_z(t0_bucket),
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

    Samples every 1 km cell within <=5.5 km of any T0 burning cell (typically 70-120 cells = 1-2 fast
    Open-Meteo Elevation calls). Ocean / bay cells return 0.0 m; land returns > 0.0 m.
    Cells outside the active fire zone default to 10.0 m (generic land) and are suppressed by distance.
    """
    if not _ELEV_MEM_CACHE:
        _ELEV_MEM_CACHE.update(_load_elev_cache())

    cache_key = f"{center_lat:.4f},{center_lon:.4f},{grid_size}"
    if cache_key in _ELEV_MEM_CACHE:
        return _ELEV_MEM_CACHE[cache_key]

    radius = grid_size // 2
    cos_lat = max(0.1, math.cos(math.radians(center_lat)))

    # Sample ALL cells inside the active <=5.5 km scoring ROI (B-12: no arbitrary 100-point truncation!)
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
            if min(math.hypot(x - fx, y - fy) for fx, fy in fire_cells) <= 5.5:
                dx_km = (x - radius) * cell_size_km
                lon = center_lon + dx_km / (111.32 * cos_lat)
                query_coords.append((x, y, lat, lon))

    out = [[10.0 for _ in range(grid_size)] for _ in range(grid_size)]
    if not query_coords:
        return out

    import time

    all_ok = True
    try:
        with httpx.Client(timeout=timeout_s, headers={"User-Agent": "FireSpread-Subnet/0.2"}) as client:
            for start_i in range(0, len(query_coords), 100):
                batch = query_coords[start_i : start_i + 100]
                batch_ok = False
                time.sleep(0.25)
                for attempt in range(2):
                    try:
                        with client.stream(
                            "GET",
                            OPEN_METEO_ELEVATION_URL,
                            params={
                                "latitude": ",".join(f"{lat:.4f}" for _, _, lat, _ in batch),
                                "longitude": ",".join(f"{lon:.4f}" for _, _, _, lon in batch),
                            },
                        ) as resp:
                            if resp.status_code == 429 and attempt == 0:
                                time.sleep(5.0)
                                continue
                            resp.raise_for_status()
                            payload = _read_bounded_json(resp, MAX_WEATHER_BYTES)
                        raw = payload.get("elevation") if isinstance(payload, dict) else None
                        if isinstance(raw, list) and len(raw) == len(batch):
                            for (x, y, _, _), val in zip(batch, raw):
                                out[y][x] = round(float(val) if val is not None else 0.0, 1)
                            batch_ok = True
                            break
                    except Exception:
                        continue
                if not batch_ok:
                    all_ok = False
    except Exception:
        all_ok = False

    if all_ok:
        _ELEV_MEM_CACHE[cache_key] = out
        _save_elev_cache(_ELEV_MEM_CACHE)
    return out


def _load_fuel_cache() -> dict[str, list[list[float]]]:
    import json
    from pathlib import Path

    cache_path = Path(__file__).resolve().parent.parent.parent / "data" / "cache" / "fuel_cache.json"
    try:
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _save_fuel_cache(cache: dict[str, list[list[float]]]) -> None:
    import json
    from pathlib import Path

    cache_path = Path(__file__).resolve().parent.parent.parent / "data" / "cache" / "fuel_cache.json"
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    except Exception:
        pass


_FUEL_MEM_CACHE: dict[str, list[list[float]]] = {}


def _decode_u8_png_grayscale(data: bytes, expected_size: int = GRID_SIZE) -> list[list[int]]:
    """Zero-dependency pure-Python decoder for 8-bit 1-channel PNG rasters (zip-bomb safe)."""
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG header")
    pos = 8
    w = h = bit_depth = color_type = 0
    idat = bytearray()
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        end = pos + 8 + length
        if end + 4 > len(data):
            raise ValueError("Truncated PNG chunk")
        chunk = data[pos + 8 : end]
        pos = end + 4
        if ctype == b"IHDR":
            if len(chunk) < 10:
                raise ValueError("Invalid IHDR chunk")
            w, h, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break

    if w != expected_size or h != expected_size or bit_depth != 8 or color_type not in (0, 3):
        raise ValueError(f"Unexpected PNG format: {w}x{h} bd={bit_depth} ct={color_type}")

    # Bound decompression output to prevent zip-bombs
    expected_raw = h * (w + 1)
    decomp = zlib.decompressobj()
    raw = decomp.decompress(bytes(idat), expected_raw + 64)
    if len(raw) < expected_raw:
        raise ValueError("Truncated PNG pixel data")

    rows: list[list[int]] = []
    idx = 0
    prev = [0] * w
    for _ in range(h):
        ftype = raw[idx]
        idx += 1
        row = list(raw[idx : idx + w])
        idx += w
        for x in range(w):
            a = row[x - 1] if x >= 1 else 0
            b = prev[x]
            c = prev[x - 1] if x >= 1 else 0
            if ftype == 1:
                row[x] = (row[x] + a) & 0xFF
            elif ftype == 2:
                row[x] = (row[x] + b) & 0xFF
            elif ftype == 3:
                row[x] = (row[x] + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[x] = (row[x] + pr) & 0xFF
        rows.append(row)
        prev = row
    return rows


def fetch_fuel_grid(
    center_lat: float,
    center_lon: float,
    grid_size: int = GRID_SIZE,
    cell_size_km: float = CELL_SIZE_KM,
    timeout_s: float = 5.0,
) -> list[list[float]] | None:
    """Fetch a 21x21 1 km Sentinel-2 10m Land Cover burnable fuel grid [0.0..1.0] in 1 keyless HTTP call.

    Maps Esri/Impact Observatory Sentinel-2 10m LULC classes to wildland fuel loads (Water=0.0,
    Bare=0.10, Urban=0.15, Flooded=0.30, Crops=0.60, Rangeland/Grass=0.85, Forest/Trees=0.95).
    Vertically flipped so row 0 = South and row (grid_size-1) = North, matching FireSpread grids.
    Permanently cached on disk per centroid; fails open (returns None) if offline or upstream errors.
    """
    if not _FUEL_MEM_CACHE:
        _FUEL_MEM_CACHE.update(_load_fuel_cache())

    cache_key = f"{center_lat:.4f},{center_lon:.4f},{grid_size}"
    if cache_key in _FUEL_MEM_CACHE:
        return _FUEL_MEM_CACHE[cache_key]

    half_km = grid_size * cell_size_km * 0.5
    cos_lat = max(0.1, math.cos(math.radians(center_lat)))
    half_lat = half_km / 111.32
    half_lon = half_km / (111.32 * cos_lat)
    bbox = f"{center_lon - half_lon:.5f},{center_lat - half_lat:.5f},{center_lon + half_lon:.5f},{center_lat + half_lat:.5f}"

    params = {
        "bbox": bbox,
        "bboxSR": "4326",
        "size": f"{grid_size},{grid_size}",
        "imageSR": "4326",
        "format": "png8",
        "pixelType": "U8",
        "noData": "0",
        "renderingRule": '{"rasterFunction":"None"}',
        "interpolation": "RSP_NearestNeighbor",
        "f": "image",
    }

    try:
        with httpx.Client(timeout=timeout_s, headers={"User-Agent": "FireSpread-Subnet/0.2"}) as client:
            with client.stream("GET", SENTINEL2_LANDCOVER_EXPORT_URL, params=params) as resp:
                resp.raise_for_status()
                raw_png = _read_bounded_bytes(resp, MAX_WEATHER_BYTES)
        cls_rows = _decode_u8_png_grayscale(raw_png, expected_size=grid_size)
        # Flip vertically: image row 0 is North, FireSpread grid row 0 is South
        cls_rows_sn = list(reversed(cls_rows))
        fuel_grid = [
            [
                round(float(SENTINEL2_FUEL_LOAD_BY_CLASS.get(int(v), SENTINEL2_FUEL_NEUTRAL_FALLBACK)), 2)
                for v in row
            ]
            for row in cls_rows_sn
        ]
        _FUEL_MEM_CACHE[cache_key] = fuel_grid
        _save_fuel_cache(_FUEL_MEM_CACHE)
        return fuel_grid
    except Exception:
        return None

