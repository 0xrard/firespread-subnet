"""Keyless human-readable Australian location resolver (OSM Nominatim + built-in town gazetteer)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import httpx

NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"
CACHE_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "cache" / "geocode_cache.json"

# State abbreviations for compact map badges
STATE_ABBR = {
    "Western Australia": "WA",
    "Northern Territory": "NT",
    "Queensland": "QLD",
    "South Australia": "SA",
    "New South Wales": "NSW",
    "Victoria": "VIC",
    "Tasmania": "TAS",
    "Australian Capital Territory": "ACT",
}

# Built-in gazetteer of ~95 Australian cities & regional/Outback towns (zero external dependency)
AU_TOWNS: list[tuple[str, str, float, float]] = [
    # Western Australia
    ("Perth", "WA", -31.9505, 115.8605),
    ("Albany", "WA", -35.0269, 117.8837),
    ("Esperance", "WA", -33.8613, 121.8914),
    ("Bunbury", "WA", -33.3271, 115.6414),
    ("Geraldton", "WA", -28.7774, 114.6150),
    ("Carnarvon", "WA", -24.8840, 113.6571),
    ("Exmouth", "WA", -21.9313, 114.1237),
    ("Karratha", "WA", -20.7364, 116.8463),
    ("Port Hedland", "WA", -20.3107, 118.6014),
    ("Broome", "WA", -17.9614, 122.2359),
    ("Derby", "WA", -17.3056, 123.6300),
    ("Fitzroy Crossing", "WA", -18.1922, 125.5686),
    ("Halls Creek", "WA", -18.2236, 127.6697),
    ("Kununurra", "WA", -15.7736, 128.7386),
    ("Wyndham", "WA", -15.4825, 128.1228),
    ("Newman", "WA", -23.3564, 119.7319),
    ("Meekatharra", "WA", -26.5928, 118.4961),
    ("Kalgoorlie", "WA", -30.7490, 121.4660),
    ("Leonora", "WA", -28.8847, 121.3314),
    ("Laverton", "WA", -28.6258, 122.4050),
    ("Wiluna", "WA", -26.5950, 120.2239),
    ("Tom Price", "WA", -22.6942, 117.7931),
    ("Marble Bar", "WA", -21.1742, 119.7492),
    ("Norseman", "WA", -32.1997, 121.7789),
    ("Eucla", "WA", -31.6761, 128.8831),
    ("Merredin", "WA", -31.4822, 118.2800),
    ("Northam", "WA", -31.6531, 116.6661),
    ("Margaret River", "WA", -33.9536, 115.0739),
    # Northern Territory
    ("Darwin", "NT", -12.4634, 130.8456),
    ("Katherine", "NT", -14.4521, 132.2699),
    ("Tennant Creek", "NT", -19.6497, 134.1910),
    ("Alice Springs", "NT", -23.6980, 133.8807),
    ("Nhulunbuy", "NT", -12.1825, 136.7819),
    ("Jabiru", "NT", -12.6710, 132.8350),
    ("Borroloola", "NT", -16.0714, 136.3069),
    ("Timber Creek", "NT", -15.6472, 130.4744),
    ("Elliott", "NT", -17.5514, 133.5419),
    ("Yulara", "NT", -25.2406, 130.9889),
    ("Mataranka", "NT", -14.9250, 133.0667),
    # Queensland
    ("Brisbane", "QLD", -27.4705, 153.0260),
    ("Cairns", "QLD", -16.9186, 145.7781),
    ("Townsville", "QLD", -19.2590, 146.8169),
    ("Mackay", "QLD", -21.1411, 149.1860),
    ("Rockhampton", "QLD", -23.3791, 150.5100),
    ("Bundaberg", "QLD", -24.8661, 152.3489),
    ("Toowoomba", "QLD", -27.5598, 151.9507),
    ("Mount Isa", "QLD", -20.7256, 139.4927),
    ("Cloncurry", "QLD", -20.7061, 140.5067),
    ("Normanton", "QLD", -17.6708, 141.0786),
    ("Georgetown", "QLD", -18.2917, 143.5489),
    ("Weipa", "QLD", -12.6300, 141.8789),
    ("Cooktown", "QLD", -15.4758, 145.2471),
    ("Coen", "QLD", -13.9431, 143.2008),
    ("Charters Towers", "QLD", -20.0764, 146.2614),
    ("Hughenden", "QLD", -20.8442, 144.2008),
    ("Longreach", "QLD", -23.4422, 144.2489),
    ("Winton", "QLD", -22.3911, 143.0383),
    ("Emerald", "QLD", -23.5273, 148.1646),
    ("Roma", "QLD", -26.5733, 148.7869),
    ("Charleville", "QLD", -26.4017, 146.2383),
    ("Boulia", "QLD", -22.9103, 139.9097),
    ("Birdsville", "QLD", -25.8992, 139.3514),
    ("Cunnamulla", "QLD", -28.0686, 145.6817),
    ("Burketown", "QLD", -17.7436, 139.5469),
    # South Australia
    ("Adelaide", "SA", -34.9285, 138.6007),
    ("Port Augusta", "SA", -32.4936, 137.7743),
    ("Port Lincoln", "SA", -34.7240, 135.8589),
    ("Ceduna", "SA", -32.1281, 133.6756),
    ("Coober Pedy", "SA", -29.0135, 134.7544),
    ("Marla", "SA", -27.3025, 133.6219),
    ("Roxby Downs", "SA", -30.5625, 136.8950),
    ("Mount Gambier", "SA", -37.8284, 140.7804),
    ("Whyalla", "SA", -33.0333, 137.5667),
    ("Renmark", "SA", -34.1742, 140.7442),
    # New South Wales & ACT
    ("Sydney", "NSW", -33.8688, 151.2093),
    ("Canberra", "ACT", -35.2809, 149.1300),
    ("Newcastle", "NSW", -32.9283, 151.7817),
    ("Wollongong", "NSW", -34.4278, 150.8931),
    ("Coffs Harbour", "NSW", -30.2963, 153.1135),
    ("Tamworth", "NSW", -31.0927, 150.9320),
    ("Dubbo", "NSW", -32.2430, 148.6048),
    ("Broken Hill", "NSW", -31.9539, 141.4539),
    ("Bourke", "NSW", -30.0906, 145.9369),
    ("Cobar", "NSW", -31.4967, 145.8389),
    ("Wagga Wagga", "NSW", -35.1082, 147.3598),
    ("Albury", "NSW", -36.0737, 146.9135),
    ("Bega", "NSW", -36.6739, 149.8422),
    ("Moree", "NSW", -29.4628, 149.8417),
    # Victoria
    ("Melbourne", "VIC", -37.8136, 144.9631),
    ("Geelong", "VIC", -38.1499, 144.3617),
    ("Ballarat", "VIC", -37.5622, 143.8503),
    ("Bendigo", "VIC", -36.7570, 144.2794),
    ("Mildura", "VIC", -34.1855, 142.1625),
    ("Horsham", "VIC", -36.7117, 142.1997),
    ("Bairnsdale", "VIC", -37.8286, 147.6278),
    ("Warrnambool", "VIC", -38.3818, 142.4880),
    # Tasmania
    ("Hobart", "TAS", -42.8821, 147.3272),
    ("Launceston", "TAS", -41.4332, 147.1441),
    ("Devonport", "TAS", -41.1789, 146.3519),
    ("Queenstown", "TAS", -42.0806, 145.5553),
]

_MEM_CACHE: dict[str, dict[str, str]] = {}
_LAST_NOMINATIM_TS = 0.0


def _haversine_and_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, str]:
    """Return (distance_km, compass_direction_from_1_to_2)."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    dist_km = 2 * r * math.asin(min(1.0, math.sqrt(a)))

    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    brng = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    compass = dirs[int((brng + 22.5) // 45.0) % 8]
    return dist_km, compass


def _nearest_au_town(lat: float, lon: float) -> tuple[str, str, float, str]:
    best = ("Australia", "AU", 99999.0, "N")
    for name, st, tla, tlo in AU_TOWNS:
        dist, compass = _haversine_and_bearing(tla, tlo, lat, lon)
        if dist < best[2]:
            best = (name, st, dist, compass)
    return best


def _load_disk_cache() -> dict[str, dict[str, str]]:
    if _MEM_CACHE:
        return _MEM_CACHE
    try:
        if CACHE_PATH.exists():
            data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _MEM_CACHE.update(data)
    except Exception:
        pass
    return _MEM_CACHE


def _save_disk_cache() -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(_MEM_CACHE, indent=2), encoding="utf-8")
    except Exception:
        pass


def _nominatim_locality(lat: float, lon: float) -> tuple[str | None, str | None]:
    """Query OpenStreetMap Nominatim politely (>=1.05s spacing) for locality/shire & state."""
    global _LAST_NOMINATIM_TS
    wait = 1.05 - (time.monotonic() - _LAST_NOMINATIM_TS)
    if wait > 0:
        time.sleep(wait)
    _LAST_NOMINATIM_TS = time.monotonic()

    try:
        resp = httpx.get(
            NOMINATIM_URL,
            params={"format": "jsonv2", "lat": f"{lat:.4f}", "lon": f"{lon:.4f}", "zoom": 13},
            headers={"User-Agent": "FireSpread-Bittensor-Subnet/0.1 (https://github.com/0xrard/firespread-subnet)"},
            timeout=6.0,
        )
        if resp.status_code != 200:
            return None, None
        j: dict[str, Any] = resp.json()
        addr = j.get("address") or {}
        locality = (
            addr.get("suburb")
            or addr.get("village")
            or addr.get("town")
            or addr.get("city_district")
            or addr.get("hamlet")
            or addr.get("locality")
            or addr.get("municipality")
            or addr.get("county")
            or addr.get("city")
        )
        state = addr.get("state")
        return (str(locality).strip() if locality else None), (str(state).strip() if state else None)
    except Exception:
        return None, None


def resolve_location_name(lat: float, lon: float, fallback_region: str = "Australia") -> str:
    """Resolve coordinates into a clear, human-readable Australian place label.

    Examples:
    - "Woodleigh (~155 km SE of Carnarvon, WA)"
    - "48 km E of Albany, WA"
    - "Near Georgetown, QLD"
    """
    cache = _load_disk_cache()
    key = f"{lat:.2f},{lon:.2f}"
    if key in cache and cache[key].get("location_name"):
        return cache[key]["location_name"]

    town_name, town_st, dist_km, compass = _nearest_au_town(lat, lon)
    locality, nom_state = _nominatim_locality(lat, lon)
    st_abbr = STATE_ABBR.get(nom_state or fallback_region, town_st)

    if dist_km <= 12.0:
        label = f"Near {town_name}, {st_abbr}"
    elif locality and locality.lower() != (nom_state or fallback_region).lower():
        if locality.lower() == town_name.lower():
            label = f"{locality} ({dist_km:.0f} km {compass}, {st_abbr})"
        else:
            label = f"{locality} ({dist_km:.0f} km {compass} of {town_name}, {st_abbr})"
    else:
        label = f"{dist_km:.0f} km {compass} of {town_name}, {st_abbr}"

    cache[key] = {"location_name": label}
    _save_disk_cache()
    return label
