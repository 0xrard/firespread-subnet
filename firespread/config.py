"""Central configuration for FireSpread Bittensor Subnet (Phase-1: Australia)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RegionBounds:
    name: str
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float


# Phase-1 Active Season Launch Region: Australia (mainland + Tasmania, excluding NZ)
# Protocol is 100% coordinate-agnostic; adding a new region requires only changing RegionBounds.
AUSTRALIA_BOUNDS = RegionBounds(
    name="Australia",
    min_lat=-44.0,
    max_lat=-10.0,
    min_lon=112.0,
    max_lon=155.0,
)

# Direct, keyless NASA LANCE FIRMS active-fire CSV feeds (updated every ~10-20 min)
FIRMS_FEEDS_7D = (
    (
        "NOAA-20",
        "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_Australia_NewZealand_7d.csv",
    ),
    (
        "NOAA-21",
        "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_Australia_NewZealand_7d.csv",
    ),
)

FIRMS_FEEDS_24H = (
    (
        "NOAA-20",
        "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_Australia_NewZealand_24h.csv",
    ),
    (
        "NOAA-21",
        "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_Australia_NewZealand_24h.csv",
    ),
)

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"

# Local grid specification: 21x21 grid of 1 km x 1 km cells (radius 10 km around cluster centroid)
GRID_RADIUS_KM = 10
GRID_SIZE = 2 * GRID_RADIUS_KM + 1  # 21
CELL_SIZE_KM = 1.0

# Active Region of Interest (ROI) for scoring: cells within 5 km of T0 active fire pixels
# Prevents vast empty desert/ocean cells from diluting scoring discrimination.
SCORING_ROI_KM = 5.0

# Cloud-Aware Voiding: if satellite evaluation window cloud cover > 85%, void the round
# so honest miners are never penalized for clouds masking thermal pixels.
CLOUD_VOID_THRESHOLD_PCT = 85.0

# Incentive mechanism hyperparameters
BRIER_WEIGHT = 0.60
LOGLOSS_WEIGHT = 0.40
PROB_CLIP_EPS = 1e-4
SIMILARITY_COPY_THRESHOLD = 0.985  # Cosine/L1 hybrid threshold to flag Sybil clones & copycats
SIMULTANEITY_WINDOW_MS = 15.0      # Responses within 15ms share Sybil penalty; >15ms later penalized as copycat
LATENCY_SOFT_MS = 1500.0
LATENCY_HARD_MS = 4000.0
EMA_ALPHA = 0.25                   # Moving average smoothing factor across settlement rounds
MIN_SKILL_GATE = 0.01              # Must beat Lazy Static Baseline by >= 1% to earn non-zero emissions

# Australian major regions for human-readable location naming
AU_STATE_HINTS = (
    ("Western Australia", -35.5, -13.5, 112.5, 129.0),
    ("Northern Territory", -26.0, -10.5, 129.0, 138.0),
    ("South Australia", -38.5, -26.0, 129.0, 141.0),
    ("Queensland", -29.0, -10.0, 138.0, 154.5),
    ("New South Wales", -37.6, -28.1, 141.0, 154.0),
    ("Victoria", -39.2, -34.0, 140.9, 150.2),
    ("Tasmania", -43.8, -39.5, 143.5, 148.6),
)


def infer_au_state(lat: float, lon: float) -> str:
    """Return approximate Australian state/territory name for a coordinate."""
    for name, min_la, max_la, min_lo, max_lo in AU_STATE_HINTS:
        if min_la <= lat <= max_la and min_lo <= lon <= max_lo:
            return name
    return "Australia"
