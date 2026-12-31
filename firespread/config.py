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
# Combines NOAA-20 + NOAA-21 VIIRS (375m) with Aqua MODIS C6.1 (1km) to close orbital swath gaps.
FIRMS_FEEDS_7D = (
    (
        "NOAA-20",
        "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_Australia_NewZealand_7d.csv",
    ),
    (
        "NOAA-21",
        "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_Australia_NewZealand_7d.csv",
    ),
    (
        "MODIS-Aqua",
        "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_Australia_NewZealand_7d.csv",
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
    (
        "MODIS-Aqua",
        "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_Australia_NewZealand_24h.csv",
    ),
)

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
# Keyless global Esri/Impact Observatory Sentinel-2 10m Land Cover (21x21 raw class PNG8 export)
SENTINEL2_LANDCOVER_EXPORT_URL = (
    "https://ic.imagery1.arcgis.com/arcgis/rest/services/Sentinel2_10m_LandCover/ImageServer/exportImage"
)
# Burnable wildland fuel load index [0.0..1.0] mapped from Esri Sentinel-2 10m LULC classes
SENTINEL2_FUEL_LOAD_BY_CLASS: dict[int, float] = {
    1: 0.00,   # Water (non-burnable barrier)
    2: 0.95,   # Trees / forest (heavy woody fuel)
    4: 0.30,   # Flooded vegetation (wet riparian/marsh)
    5: 0.60,   # Crops / agriculture (moderate seasonal fuel)
    7: 0.15,   # Built area / urban (structures & roads firebreak)
    8: 0.10,   # Bare ground / rock / salt flat (minimal continuous fuel)
    9: 0.00,   # Snow / ice (non-burnable)
    10: 0.75,  # Clouds / unknown (neutral Australian land fallback)
    11: 0.85,  # Rangeland / grass / shrub / savanna (fast fine fuel)
}
SENTINEL2_FUEL_NEUTRAL_FALLBACK = 0.75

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

# Calibrated 4-bin radial distance climatology baseline, updated walk-forward equal-round-weighted
# from prior settled rounds via Beta-Binomial shrinkage (zero lookahead).
# Defeats 2-constant climatology, uniform baselines, AND distance-only lookup tables without weather (A1).
CLIMATOLOGY_PRIOR_BINS: tuple[tuple[float, float], ...] = (
    (0.0, 0.35),    # d == 0 km (currently burning at T0)
    (1.5, 0.145),   # 0 < d <= 1.5 km (immediate 1-cell ring)
    (3.0, 0.036),   # 1.5 < d <= 3.0 km (mid-ring)
    (5.0, 0.011),   # 3.0 < d <= 5.0 km (outer burnable ROI)
    (999.0, 0.003), # > 5.0 km far background outside ROI
)
CLIMATOLOGY_PRIOR_STRENGTH_ROUNDS = 10.0  # Equal-round shrinkage preventing 1 outlier fire from spiking baseline
CLIMATOLOGY_MIN_RATE = 0.008              # Floor preventing LogLoss blow-up on rare outer-ring ignitions

# Continuous cliff-free 5-channel anti-Sybil & soft arrival-ordered cluster sharing (A3 + A4)
CLUSTER_RESIDUAL_COS_FLOOR = 0.84   # Residual cosine floor (avoids false-flagging independent physics while catching correlated clones)
CLUSTER_RESIDUAL_COS_SPAN = 0.15    # Smooth ramp from floor to 1.0 (zero cliff!)
CLUSTER_L1_DECAY_SCALE = 0.12       # Smoothed L1 decay modulating residual cosine
CLUSTER_AFF_VCOS_FLOOR = 0.960      # Scale/shrink-invariant raw cosine floor (catches shrink->mean)
CLUSTER_AFF_VCOS_SPAN = 0.035       # Smooth ramp for affine/shrink coalitions
CLUSTER_AFF_L1_DECAY_SCALE = 0.25   # Gentle L1 decay for affine/shrink coalitions
CLUSTER_PROX_L1_SCALE = 0.012       # Tight raw-space L1 proximity scale (near-clones only; 0.019 false-flagged independent physics)
CLUSTER_PROX_VCOS_FLOOR = 0.94      # Tight raw cosine floor for proximity cluster detection
CLUSTER_PROX_VCOS_SPAN = 0.06
# Detail (high-pass) channel: a smooth-noise clone keeps the base forecast's fine detail while its
# low-frequency field diverges, so core-masked affine-invariant high-pass residual stays small even
# at amp=0.15 where outer-ROI zero-clipping would otherwise inject edge noise.
CLUSTER_DETAIL_HP_K = 9             # Moving-average window removed to isolate fine detail
CLUSTER_DETAIL_CORE_QUANTILE = 0.65 # Active unclipped core quantile avoiding outer-ROI zero-clip distortion
CLUSTER_DETAIL_AFFRESID_CEIL = 0.39 # Tight high-pass affine residual ceiling (catches amp=0.15 clones without hitting honest physics)
CLUSTER_DETAIL_AFFRESID_SPAN = 0.11
CLUSTER_DETAIL_VCOS_FLOOR = 0.58    # Raw cosine floor for the detail channel (survives amp=0.15 low-freq drift)
CLUSTER_DETAIL_VCOS_SPAN = 0.14
CLUSTER_DETAIL_L1_FLOOR = 0.020     # Detail channel only rescues large-L1 (smooth-perturbed) pairs
CLUSTER_DETAIL_L1_SPAN = 0.015
CLUSTER_DETAIL_CAP = 0.98           # Detail channel alone never claims exact-clone certainty
CLUSTER_IID_SMOOTH_K = 7            # 1D moving-average window separating i.i.d. pixel noise from spatial physics
CLUSTER_IID_RATIO_CEIL = 0.60       # Affine-aligned noise-cancellation ratio below which diffs look like i.i.d. noise
CLUSTER_IID_RATIO_SPAN = 0.16
CLUSTER_IID_SM_L1_SCALE = 0.024     # Smoothed affine-aligned L1 scale after denoising
CLUSTER_IID_VCOS_FLOOR = 0.78       # Denoised cosine floor (ensures random unrelated forecasts stay at 0)
CLUSTER_IID_VCOS_SPAN = 0.14
CLUSTER_IID_STDMAD_CEIL = 1.48      # Active-diff std/MAD ceiling (i.i.d. uniform/sign/gauss sit at 1.00-1.33; spatial physics diffs sit >=1.50)
CLUSTER_IID_STDMAD_SPAN = 0.16
CLUSTER_IID_AC1_CEIL = 0.55         # Lag-1 autocorrelation ceiling (i.i.d. noise ~0.0-0.33; isotropic-vs-wind physics sits >=0.66)
CLUSTER_IID_AC1_SPAN = 0.20
CLUSTER_SOFT_EXPONENT = 1.15        # Soft coalition sharing exponent (~0.85-1.0 total for noisy/smooth/shrink clones; exact clones stay 1/k^2)
CLUSTER_KERNEL_FLOOR = 0.35         # Retained for backward-compatible imports
EXACT_CLONE_SIM_THRESHOLD = 0.985   # Exact/near-exact duplicate threshold
EXACT_CLONE_L1_THRESHOLD = 0.005    # Mean L1 distance threshold for exact clones
SIMILARITY_COPY_THRESHOLD = 0.985   # Retained for backward-compatible imports
SIMULTANEITY_WINDOW_MS = 200.0      # Realistic network RTT jitter window for soft arrival weighting
LATE_ARRIVAL_MAX_PENALTY = 2.5      # Max extra cluster mass weight for delayed copies (never hard-zero!)
LATE_ARRIVAL_RAMP_MS = 400.0        # Delay ramp scale beyond SIMULTANEITY_WINDOW_MS
LATE_ARRIVAL_KERNEL_FLOOR = 0.45    # Late amplification only for high-confidence similarity (remote honest models keep simultaneity sharing)
LATE_ARRIVAL_KERNEL_SPAN = 0.35     # Full late amplification at kernel >= 0.80 (exact/noisy/shrink/smooth copies)

# Strict timing & network safety bounds
LATENCY_SOFT_MS = 1500.0
LATENCY_HARD_MS = 4000.0            # Strict 4.0s hard timeout enforced in both client and scoring
ROUND_TOTAL_DEADLINE_S = 10.0       # Total wall-clock cap per validator round fan-out
MAX_PAYLOAD_BYTES = 256 * 1024      # 256 KB cap for miner requests and responses
MAX_FIRMS_BYTES = 25 * 1024 * 1024  # 25 MB safety cap for NASA FIRMS CSV download
MAX_WEATHER_BYTES = 5 * 1024 * 1024 # 5 MB safety cap for Open-Meteo JSON response
MAX_STRING_LEN = 128                # Max length for miner_name / model_family / round_id / region
COMMIT_DEADLINE_MARGIN_S = 1800.0        # Minimum safety margin before T0 + horizon (30 min)
MIN_COMMIT_LEAD_TIME_S = 2.0 * 3600.0    # Receipt must arrive >= 2h strictly before actual T1 overpass
COMMIT_MAX_DELAY_AFTER_T0_S = 9.0 * 3600.0  # Reject late commitments > 9.0h after T0 (tolerates FIRMS + CI cron jitter)

# Pooled reward (official E[gated] horizon), EMA reputation, anti-banking & robust consensus (A2 + A5)
EMA_ALPHA = 0.25
EMA_ABSENT_DECAY = 0.90                  # Decay EMA by 10% per missed non-void round
EMA_POOLED_DECAY = 0.98                  # Strictly proper rolling linear pooling (~50-round window; lets upgraded models recover)
ABSENT_PROPER_PENALTY_FRAC = 0.06        # Absent non-void round incurs -6% baseline loss penalty + 0 credit (blocks cherry-picking)
EMA_COLLAPSE_SKILL_WARN = -0.15          # Round skill below this triggers rapid EMA collapse decay
EMA_COLLAPSE_SKILL_CUT = -0.30           # Round skill below this immediately zeroes EMA (stops uniform banking)
EMA_COLLAPSE_KEEP = 0.20                 # Fraction of prior EMA retained on severe performance collapse
MIN_SKILL_GATE = 0.01                    # Must beat calibrated 4-bin climatology baseline by >= +1% pooled
LOSS_DENOM_FLOOR = 0.05                  # Denominator floor preventing quiet-round ratio blow-up
BRIER_DENOM_FLOOR = 0.02
CONSENSUS_MAX_MINER_WEIGHT = 0.35   # Consensus-only per-CLUSTER cap (never lifts small weights; excess anchors to climatology)
CONSENSUS_NEFF_PRIOR = 1.5          # Retained for backward-compatible imports; superseded by cluster-level trust below
CONSENSUS_CLUSTER_KERNEL_THRESHOLD = 0.50  # Kernel at/above which miners form one consensus cluster (Sybil copies = 1 cluster)
CONSENSUS_CLUSTER_MIN_BASELINE_DEV = 0.08  # ...only if both materially deviate from baseline (near-baseline grids share residual shape without copying)
CONSENSUS_TRUST_SINGLE_CLUSTER = 0.40      # Trust for one effective cluster; trust = 1 - (1-this)/n_eff_cluster^2
CONSENSUS_AGREEMENT_L1_FULL = 0.12  # Top-2 cluster mean-L1 at/below which independent clusters fully agree
CONSENSUS_AGREEMENT_L1_ZERO = 0.35  # Top-2 cluster mean-L1 at/above which consensus stays at baseline (attacker vs honest)
CONSENSUS_P_MAX = 0.92              # Plausible probability ceiling for ALL consensus aggregations
NEWCOMER_PROBATION_ROUNDS = 4       # Mandatory 4-round probation (r1-r3 weight=0, r4 full; blocks ID-reset 0/17, delays honest only 3 rounds)
NEWCOMER_RAMP_ROUNDS = 4            # Additional ramp rounds after probation to reach full weight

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
