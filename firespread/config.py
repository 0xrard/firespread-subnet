"""Central configuration for FireSpread Bittensor Subnet (Phase-1: Australia)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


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

# Active Region of Interest (ROI) for scoring: burnable land cells within 5 km of T0 active fire pixels
SCORING_ROI_KM = 5.0

# Cloud-Aware Voiding: if satellite T1 overpass cloud cover > 85%, void the round
CLOUD_VOID_THRESHOLD_PCT = 85.0

# Incentive mechanism hyperparameters
BRIER_WEIGHT = 0.60
LOGLOSS_WEIGHT = 0.40
PROB_CLIP_EPS = 1e-4

# Calibrated empirical climatology baseline (burning T0 vs non-burning ROI), updated walk-forward
# from prior settled rounds via Beta-Binomial shrinkage. Replaces uncalibrated 0.95/0.02 static ref
# so 2-constant climatology and uniform baselines fail the +1% gate while spatial spread models pass.
CLIMATOLOGY_PRIOR_BINS: tuple[tuple[float, float], ...] = (
    (0.0, 0.35),    # Currently burning at T0 (empirical VIIRS persistence ~0.34-0.39)
    (5.0, 0.052),   # Non-burning burnable land inside <=5 km ROI (empirical ~0.0515)
    (999.0, 0.005), # Far background outside ROI
)

# Structural residual-kernel cluster anti-copy / Sybil parameters
CLUSTER_KERNEL_SIGMA = 0.035        # Residual L1 scale for soft similarity kernel
CLUSTER_KERNEL_FLOOR = 0.35         # Ignore weak incidental overlap below this kernel value
EXACT_CLONE_SIM_THRESHOLD = 0.985   # Exact/near-exact duplicate threshold
EXACT_CLONE_L1_THRESHOLD = 0.005    # Mean L1 distance threshold for exact clones
SIMILARITY_COPY_THRESHOLD = 0.985   # Retained for backward-compatible imports
SIMULTANEITY_WINDOW_MS = 200.0      # Realistic network RTT jitter window for delayed copycat check

# Strict timing & network safety bounds
LATENCY_SOFT_MS = 1500.0
LATENCY_HARD_MS = 4000.0            # Strict 4.0s hard timeout enforced in both client and scoring
ROUND_TOTAL_DEADLINE_S = 10.0       # Total wall-clock cap per validator round fan-out
MAX_PAYLOAD_BYTES = 256 * 1024      # 256 KB cap for miner requests and responses
MAX_FIRMS_BYTES = 25 * 1024 * 1024  # 25 MB safety cap for NASA FIRMS CSV download
MAX_WEATHER_BYTES = 5 * 1024 * 1024 # 5 MB safety cap for Open-Meteo JSON response
MAX_STRING_LEN = 128                # Max length for miner_name / model_family / round_id / region
COMMIT_DEADLINE_MARGIN_S = 1800.0   # Forecast receipt must arrive >= 30 min before T0 + horizon

# Pooled reward, EMA reputation & robust consensus hardening
EMA_ALPHA = 0.25
EMA_ABSENT_DECAY = 0.90             # Decay EMA by 10% per missed non-void round
MIN_SKILL_GATE = 0.01               # Must beat calibrated climatology baseline by >= +1% pooled
LOSS_DENOM_FLOOR = 0.05             # Denominator floor preventing quiet-round ratio blow-up
BRIER_DENOM_FLOOR = 0.02
CONSENSUS_MAX_MINER_WEIGHT = 0.50   # Per-miner cap in consensus when >= 2 miners are weighted
CONSENSUS_P_MAX = 0.92              # Plausible probability ceiling for consensus aggregation
NEWCOMER_RAMP_ROUNDS = 4            # Rounds required for a new UID to reach full consensus weight cap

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


def load_runtime_config(deploy_file: Path | None = None) -> dict[str, Any]:
    """Load Bittensor runtime settings from environment variables with testnet_deployment.json fallback."""
    deploy_info: dict[str, Any] = {}
    if deploy_file is not None and deploy_file.exists():
        try:
            deploy_info = json.loads(deploy_file.read_text(encoding="utf-8"))
        except Exception:
            deploy_info = {}

    env_netuid = os.getenv("FIRESPREAD_NETUID", "").strip()
    netuid: int | None
    if env_netuid:
        try:
            netuid = int(env_netuid)
        except ValueError:
            netuid = deploy_info.get("netuid")
    else:
        netuid = deploy_info.get("netuid")

    network = os.getenv("BITTENSOR_NETWORK", "").strip() or str(deploy_info.get("network") or "test")
    wallet_name = os.getenv("BITTENSOR_WALLET_NAME", "").strip() or str(
        deploy_info.get("wallet_name") or "firespread_testnet"
    )
    validator_hotkey = os.getenv("BITTENSOR_VALIDATOR_HOTKEY", "").strip() or str(
        deploy_info.get("validator_hotkey_name") or "validator"
    )
    return {
        "network": network,
        "netuid": int(netuid) if netuid is not None else None,
        "wallet_name": wallet_name,
        "validator_hotkey": validator_hotkey,
        "deploy_info": deploy_info,
    }
