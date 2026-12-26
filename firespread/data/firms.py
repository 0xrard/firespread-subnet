"""Live keyless NASA LANCE FIRMS VIIRS 375m ingestion and fire-cluster extraction."""

from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import httpx

from firespread.config import (
    AUSTRALIA_BOUNDS,
    FIRMS_FEEDS_24H,
    FIRMS_FEEDS_7D,
    MAX_FIRMS_BYTES,
    RegionBounds,
    infer_au_state,
)


@dataclass(frozen=True)
class FireDetection:
    satellite: str
    lat: float
    lon: float
    dt: datetime
    frp: float
    confidence: str
    daynight: str


@dataclass
class SatellitePass:
    dt: datetime
    detections: list[FireDetection]

    @property
    def centroid(self) -> tuple[float, float]:
        n = len(self.detections)
        return (
            sum(d.lat for d in self.detections) / n,
            sum(d.lon for d in self.detections) / n,
        )

    @property
    def max_frp(self) -> float:
        return max((d.frp for d in self.detections), default=0.0)


@dataclass
class FireCluster:
    cluster_id: str
    region: str
    center_lat: float
    center_lon: float
    total_detections: int
    spread_km: float
    max_frp: float
    latest_dt: datetime
    passes: list[SatellitePass]


def km_offsets(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    """Local tangent-plane offset (dx_east_km, dy_north_km) relative to (lat0, lon0)."""
    dy = (lat - lat0) * 111.32
    dx = (lon - lon0) * 111.32 * math.cos(math.radians(lat0))
    return dx, dy


def parse_firms_dt(acq_date: str, acq_time: str) -> datetime:
    t = acq_time.strip().zfill(4)
    return datetime.strptime(f"{acq_date.strip()} {t}", "%Y-%m-%d %H%M").replace(tzinfo=timezone.utc)


def fetch_firms_detections(
    window: str = "7d",
    bounds: RegionBounds = AUSTRALIA_BOUNDS,
    timeout_s: float = 25.0,
    max_bytes: int = MAX_FIRMS_BYTES,
) -> list[FireDetection]:
    """Fetch keyless NOAA-20 & NOAA-21 VIIRS 375m detections with per-feed fault isolation and byte cap (B-10)."""
    feeds = FIRMS_FEEDS_7D if window == "7d" else FIRMS_FEEDS_24H
    detections: list[FireDetection] = []
    succeeded_feeds = 0
    last_exc: Exception | None = None

    with httpx.Client(timeout=timeout_s, headers={"User-Agent": "FireSpread-Subnet/0.2"}) as client:
        for sat_name, url in feeds:
            try:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes():
                        total += len(chunk)
                        if total > max_bytes:
                            raise RuntimeError(f"FIRMS feed {sat_name} exceeded {max_bytes} byte cap")
                        chunks.append(chunk)
                text = b"".join(chunks).decode("utf-8", errors="replace")
                succeeded_feeds += 1
            except Exception as exc:
                last_exc = exc
                continue

            reader = csv.DictReader(io.StringIO(text))
            for row in reader:
                try:
                    lat = float(row["latitude"])
                    lon = float(row["longitude"])
                except (KeyError, ValueError, TypeError):
                    continue
                if not (math.isfinite(lat) and math.isfinite(lon)):
                    continue
                if not (bounds.min_lat <= lat <= bounds.max_lat and bounds.min_lon <= lon <= bounds.max_lon):
                    continue
                conf = (row.get("confidence") or "").strip().lower()
                if conf in ("low", "l"):
                    continue
                ftype = (row.get("type") or "0").strip()
                if ftype not in ("", "0"):
                    continue
                try:
                    dt = parse_firms_dt(row["acq_date"], row["acq_time"])
                    frp = float(row.get("frp") or 0.0)
                except (KeyError, ValueError, TypeError):
                    continue
                if not math.isfinite(frp) or frp < 0.0:
                    continue
                detections.append(
                    FireDetection(
                        satellite=sat_name,
                        lat=lat,
                        lon=lon,
                        dt=dt,
                        frp=frp,
                        confidence=conf,
                        daynight=(row.get("daynight") or "D").strip(),
                    )
                )

    if succeeded_feeds == 0 and last_exc is not None:
        raise RuntimeError(f"All NASA FIRMS feeds failed: {last_exc}") from last_exc

    detections.sort(key=lambda d: d.dt)
    return detections


def extract_fire_clusters(
    detections: list[FireDetection],
    bucket_deg: float = 0.16,
    min_detections: int = 12,
    min_passes: int = 2,
    min_spread_km: float = 1.2,
    pass_gap_hours: float = 2.0,
) -> list[FireCluster]:
    """Group detections into spreading wildfire clusters while filtering static industrial flares."""
    buckets: dict[tuple[int, int], list[FireDetection]] = defaultdict(list)
    for d in detections:
        key = (round(d.lat / bucket_deg), round(d.lon / bucket_deg))
        buckets[key].append(d)

    clusters: list[FireCluster] = []
    for (by, bx), pts in buckets.items():
        if len(pts) < min_detections:
            continue
        lat0 = sum(p.lat for p in pts) / len(pts)
        lon0 = sum(p.lon for p in pts) / len(pts)
        spread_km = max(math.hypot(*km_offsets(p.lat, p.lon, lat0, lon0)) for p in pts)
        if spread_km < min_spread_km:
            # Static industrial/flare hotspot — reject
            continue

        pts_sorted = sorted(pts, key=lambda p: p.dt)
        passes: list[SatellitePass] = []
        gap_td = timedelta(hours=pass_gap_hours)
        for p in pts_sorted:
            if not passes or (p.dt - passes[-1].dt) > gap_td:
                passes.append(SatellitePass(dt=p.dt, detections=[p]))
            else:
                passes[-1].detections.append(p)

        if len(passes) < min_passes:
            continue

        state = infer_au_state(lat0, lon0)
        cid = f"AU-{state[:3].upper()}-{abs(by)}_{bx}"
        clusters.append(
            FireCluster(
                cluster_id=cid,
                region=state,
                center_lat=lat0,
                center_lon=lon0,
                total_detections=len(pts),
                spread_km=spread_km,
                max_frp=max(p.frp for p in pts),
                latest_dt=pts_sorted[-1].dt,
                passes=passes,
            )
        )

    clusters.sort(key=lambda c: (c.latest_dt, c.total_detections), reverse=True)
    return clusters
