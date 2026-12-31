"""FireSpread Incentive Mechanism — Strictly Proper Pooled Scoring, Calibrated Climatology,
Residual-Kernel Cluster Anti-Sybil/Copycat & Robust Reputation-Weighted Consensus.

Security & Economic Invariants (post-audit hardened):
1. Calibrated Climatology Baseline (A1) + Burnable Land ROI Mask (B-12):
   Baseline uses empirical distance-bin burn rates updated walk-forward from prior settled rounds,
   and ocean cells (DEM <= 0m, not burning at T0) are excluded from scoring ROI and masked to 0.0.
2. Strictly Proper Linear Pooled Reward (A2):
   Loss L = 0.60*Brier + 0.40*(LogLoss/ln2) is strictly proper. Miners earn signed linear loss
   improvement (baseline_loss - miner_loss) pooled across rounds with denominator flooring.
   No per-round ratio truncation and no convex exponent (** 1.5), eliminating extreme-prob gambling.
   The >= +1% skill gate is applied to pooled skill before payout.
3. Structural Residual-Kernel Cluster Sharing + Monotonic Arrival Timing (A3 + A4):
   Pairwise similarity is measured over residuals (forecast - climatology_baseline) using a smooth
   L1-RBF + cosine kernel so noisy/shifted/affine Sybil clones share cluster credit (~1 miner total)
   instead of scaling linearly with k. Timing uses validator monotonic arrival timestamps with a
   realistic 200ms RTT window so honest remote miners are never false-positive hard-zeroed.
4. Robust Consensus & Reputation Dynamics (A5 + B-08 + B-13):
   Strict grid & unique-UID validation before scoring; cold-start consensus falls back to calibrated
   climatology (never uniform unverified miners); per-miner weight cap (0.50), probability clip,
   weighted-median aggregation (>=3 miners), land masking, newcomer zero-prior ramp, and absent decay.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np

from firespread.config import (
    ABSENT_PROPER_PENALTY_FRAC,
    BRIER_DENOM_FLOOR,
    BRIER_WEIGHT,
    CLIMATOLOGY_MIN_RATE,
    CLIMATOLOGY_PRIOR_BINS,
    CLIMATOLOGY_PRIOR_STRENGTH_ROUNDS,
    CLOUD_VOID_THRESHOLD_PCT,
    CLUSTER_AFF_L1_DECAY_SCALE,
    CLUSTER_AFF_VCOS_FLOOR,
    CLUSTER_AFF_VCOS_SPAN,
    CLUSTER_DETAIL_AFFRESID_CEIL,
    CLUSTER_DETAIL_AFFRESID_SPAN,
    CLUSTER_DETAIL_CAP,
    CLUSTER_DETAIL_CORE_QUANTILE,
    CLUSTER_DETAIL_HP_K,
    CLUSTER_DETAIL_L1_FLOOR,
    CLUSTER_DETAIL_L1_SPAN,
    CLUSTER_DETAIL_VCOS_FLOOR,
    CLUSTER_DETAIL_VCOS_SPAN,
    CLUSTER_IID_AC1_CEIL,
    CLUSTER_IID_AC1_SPAN,
    CLUSTER_IID_RATIO_CEIL,
    CLUSTER_IID_RATIO_SPAN,
    CLUSTER_IID_SM_L1_SCALE,
    CLUSTER_IID_SMOOTH_K,
    CLUSTER_IID_STDMAD_CEIL,
    CLUSTER_IID_STDMAD_SPAN,
    CLUSTER_IID_VCOS_FLOOR,
    CLUSTER_IID_VCOS_SPAN,
    CLUSTER_L1_DECAY_SCALE,
    CLUSTER_PROX_L1_SCALE,
    CLUSTER_PROX_VCOS_FLOOR,
    CLUSTER_PROX_VCOS_SPAN,
    CLUSTER_RESIDUAL_COS_FLOOR,
    CLUSTER_RESIDUAL_COS_SPAN,
    CLUSTER_SOFT_EXPONENT,
    CONSENSUS_AGREEMENT_L1_FULL,
    CONSENSUS_AGREEMENT_L1_ZERO,
    CONSENSUS_CLUSTER_KERNEL_THRESHOLD,
    CONSENSUS_CLUSTER_MIN_BASELINE_DEV,
    CONSENSUS_MAX_MINER_WEIGHT,
    CONSENSUS_P_MAX,
    CONSENSUS_TRUST_SINGLE_CLUSTER,
    EMA_ABSENT_DECAY,
    EMA_ALPHA,
    EMA_COLLAPSE_KEEP,
    EMA_COLLAPSE_SKILL_CUT,
    EMA_COLLAPSE_SKILL_WARN,
    EMA_POOLED_DECAY,
    EXACT_CLONE_L1_THRESHOLD,
    EXACT_CLONE_SIM_THRESHOLD,
    LATE_ARRIVAL_KERNEL_FLOOR,
    LATE_ARRIVAL_KERNEL_SPAN,
    LATE_ARRIVAL_MAX_PENALTY,
    LATE_ARRIVAL_RAMP_MS,
    LATENCY_HARD_MS,
    LATENCY_SOFT_MS,
    LOGLOSS_WEIGHT,
    LOSS_DENOM_FLOOR,
    MIN_SKILL_GATE,
    NEWCOMER_PROBATION_ROUNDS,
    NEWCOMER_RAMP_ROUNDS,
    PROB_CLIP_EPS,
    SIMILARITY_COPY_THRESHOLD,
    SIMULTANEITY_WINDOW_MS,
)
from firespread.data.grid import compute_roi_mask
from firespread.protocol import FireChallenge, MinerForecast, MinerScoreDetail, RoundSettlement


def _validate_grid_array(grid: Any, expected_size: int) -> np.ndarray | None:
    """Validate that grid is an (N x N) matrix of finite floats in [0, 1]. Returns None if invalid."""
    if not isinstance(grid, (list, np.ndarray)) or len(grid) != expected_size:
        return None
    try:
        arr = np.asarray(grid, dtype=np.float64)
    except Exception:
        return None
    if arr.shape != (expected_size, expected_size):
        return None
    if not np.all(np.isfinite(arr)):
        return None
    if float(np.min(arr)) < 0.0 or float(np.max(arr)) > 1.0:
        return None
    return arr


def compute_land_mask(
    fire_grid_t0: list[list[float]],
    elevation_grid: list[list[float]] | None = None,
) -> np.ndarray:
    """Return boolean (N x N) mask of burnable land cells (elevation > 0m or burning at T0)."""
    g0 = np.asarray(fire_grid_t0, dtype=np.float64)
    n = g0.shape[0]
    if elevation_grid is None or len(elevation_grid) != n:
        return np.ones((n, n), dtype=bool)
    try:
        elev = np.asarray(elevation_grid, dtype=np.float64)
    except Exception:
        return np.ones((n, n), dtype=bool)
    if elev.shape != (n, n) or not np.all(np.isfinite(elev)):
        return np.ones((n, n), dtype=bool)
    return (elev > 0.0) | (g0 > 0.0)


def compute_burnable_roi_mask(
    fire_grid_t0: list[list[float]],
    elevation_grid: list[list[float]] | None = None,
) -> np.ndarray:
    """Active <=5 km ROI excluding non-burnable ocean/water cells (A1 + B-12)."""
    roi = compute_roi_mask(fire_grid_t0)
    land = compute_land_mask(fire_grid_t0, elevation_grid)
    return roi & land


def compute_distance_grid(fire_grid_t0: list[list[float]]) -> np.ndarray:
    """Euclidean distance (in grid cells = km) from each cell to the nearest T0 active fire cell."""
    g0 = np.asarray(fire_grid_t0, dtype=np.float64)
    n = g0.shape[0]
    fire_coords = np.argwhere(g0 > 0.0)
    if len(fire_coords) == 0:
        return np.full((n, n), 999.0, dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(n, dtype=np.float64), np.arange(n, dtype=np.float64), indexing="ij")
    min_d2 = np.full((n, n), np.inf, dtype=np.float64)
    for fy, fx in fire_coords:
        d2 = (yy - fy) ** 2 + (xx - fx) ** 2
        min_d2 = np.minimum(min_d2, d2)
    return np.sqrt(min_d2)


def compute_climatology_baseline(
    fire_grid_t0: list[list[float]],
    elevation_grid: list[list[float]] | None = None,
    distance_rates: Sequence[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Compute calibrated 4-bin radial distance climatology probability grid (masked to burnable land)."""
    bins = distance_rates or CLIMATOLOGY_PRIOR_BINS
    dist = compute_distance_grid(fire_grid_t0)
    base = np.full(dist.shape, float(bins[-1][1]), dtype=np.float64)
    for max_d, rate in reversed(bins):
        base = np.where(dist <= float(max_d) + 1e-9, float(rate), base)
    land = compute_land_mask(fire_grid_t0, elevation_grid)
    base = np.where(land, base, 0.0)
    return np.clip(base, 0.0, 1.0)


def fit_climatology_rates(
    past_t0_grids: Sequence[list[list[float]]],
    past_t1_grids: Sequence[list[list[float]]],
    past_elev_grids: Sequence[list[list[float]] | None] | None = None,
    prior_strength: float = CLIMATOLOGY_PRIOR_STRENGTH_ROUNDS,
) -> tuple[tuple[float, float], ...]:
    """Walk-forward equal-round Empirical-Bayes calibration of 4-bin radial climatology rates (A1).

    Each prior settled round contributes equal weight (preventing one outlier mega-fire from spiking
    all subsequent rounds) shrunk toward `CLIMATOLOGY_PRIOR_BINS` with floor `CLIMATOLOGY_MIN_RATE`.
    """
    edges = [b[0] for b in CLIMATOLOGY_PRIOR_BINS]
    priors = [b[1] for b in CLIMATOLOGY_PRIOR_BINS]
    rate_sums = [float(prior_strength) * float(p) for p in priors]
    round_counts = [float(prior_strength) for _ in priors]

    elev_list = past_elev_grids if past_elev_grids is not None else [None] * len(past_t0_grids)
    for g0, g1, elev in zip(past_t0_grids, past_t1_grids, elev_list):
        dist = compute_distance_grid(g0)
        roi = compute_burnable_roi_mask(g0, elev)
        y = np.asarray(g1, dtype=np.float64)
        if y.shape != dist.shape:
            continue
        prev_edge = -1.0
        for idx, edge in enumerate(edges):
            if idx == 0:
                m = roi & (dist <= 1e-9)
            else:
                m = roi & (dist > prev_edge + 1e-9) & (dist <= edge + 1e-9)
            prev_edge = edge
            cnt = int(np.sum(m))
            if cnt > 0:
                rate_sums[idx] += float(np.mean(y[m] > 0.0))
                round_counts[idx] += 1.0

    fitted: list[tuple[float, float]] = []
    for idx, edge in enumerate(edges):
        p_hat = rate_sums[idx] / max(round_counts[idx], 1e-9)
        lo_floor = CLIMATOLOGY_MIN_RATE if edge <= 5.0 else 0.002
        fitted.append((edge, round(float(np.clip(p_hat, lo_floor, 0.85)), 5)))
    return tuple(fitted)


def brier_and_logloss(probs: np.ndarray, targets: np.ndarray) -> tuple[float, float, float]:
    """Compute Brier score, Log-Loss, and composite strictly Proper Loss on 1D ROI vectors."""
    p = np.clip(probs.astype(np.float64), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
    y = targets.astype(np.float64)
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    proper_loss = BRIER_WEIGHT * brier + LOGLOSS_WEIGHT * (logloss / math.log(2.0))
    return brier, logloss, proper_loss


def timeliness_multiplier(latency_ms: float) -> float:
    """Full 1.0 credit <= 1500ms, linear decay to 0.5 at 4000ms, 0.0 strictly above 4000ms."""
    if not math.isfinite(latency_ms) or latency_ms < 0.0:
        return 0.0
    if latency_ms <= LATENCY_SOFT_MS:
        return 1.0
    if latency_ms > LATENCY_HARD_MS:
        return 0.0
    frac = (latency_ms - LATENCY_SOFT_MS) / (LATENCY_HARD_MS - LATENCY_SOFT_MS)
    return 1.0 - 0.5 * frac


def pairwise_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Hybrid L1 + centered cosine similarity in [0, 1]."""
    l1_sim = 1.0 - float(np.mean(np.abs(v1 - v2)))
    c1 = v1 - float(np.mean(v1))
    c2 = v2 - float(np.mean(v2))
    n1 = float(np.linalg.norm(c1))
    n2 = float(np.linalg.norm(c2))
    if n1 < 1e-9 and n2 < 1e-9:
        cos_sim = 1.0
    elif n1 < 1e-9 or n2 < 1e-9:
        cos_sim = 0.0
    else:
        cos_sim = max(0.0, float(np.dot(c1, c2) / (n1 * n2)))
    return 0.5 * max(0.0, l1_sim) + 0.5 * cos_sim


def _smooth_1d(vec: np.ndarray, k: int = CLUSTER_IID_SMOOTH_K) -> np.ndarray:
    """Edge-padded 1D moving average over ROI vectors to average out i.i.d. pixel Sybil noise."""
    if len(vec) < k or k <= 1:
        return vec
    pad = k // 2
    padded = np.pad(vec, pad, mode="edge")
    return np.convolve(padded, np.ones(k, dtype=np.float64) / float(k), mode="valid")


def _centered_cos_pos(a: np.ndarray, b: np.ndarray) -> float:
    ca = a - float(np.mean(a))
    cb = b - float(np.mean(b))
    na = float(np.linalg.norm(ca))
    nb = float(np.linalg.norm(cb))
    if na < 1e-9 and nb < 1e-9:
        return 1.0
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return max(0.0, float(np.dot(ca, cb) / (na * nb)))


def _affine_aligned_iid_metrics(
    a: np.ndarray,
    b: np.ndarray,
    k: int = CLUSTER_IID_SMOOTH_K,
) -> tuple[float, float, float, float] | None:
    """Symmetric affine-aligned denoising & whiteness metrics for `s_iid`.

    Fits positive-slope linear projections `b ≈ c0 + c1*a` and `a ≈ c0' + c1'*b` so
    `shrink-to-mean + i.i.d. noise` coalitions cannot mask i.i.d. cancellation behind a
    global amplitude shift. Also returns active-diff `std/MAD` (peakedness) and `|ac1|`
    (lag-1 spatial autocorrelation) so spatially structured differences between honest
    independent physics/ML models are cleanly separated from white pixel noise.
    """
    ca = a - float(np.mean(a))
    cb = b - float(np.mean(b))
    va = float(np.dot(ca, ca))
    vb = float(np.dot(cb, cb))
    if va < 1e-12 or vb < 1e-12:
        return None
    cov = float(np.dot(ca, cb))
    if cov <= 0.0:
        return None
    slope_ab = cov / va
    slope_ba = cov / vb
    if slope_ab <= 0.2 or slope_ba <= 0.2:
        return None

    def _dir_metrics(d: np.ndarray) -> tuple[float, float, float, float]:
        mad = float(np.mean(np.abs(d)))
        sm = float(np.mean(np.abs(_smooth_1d(d, k))))
        if mad <= 1e-9:
            return 0.0, 0.0, 1.0, 0.0
        nr = sm / mad
        nz = np.abs(d) > 0.002
        dnz = d[nz] if int(np.sum(nz)) >= 8 else d
        mad_nz = float(np.mean(np.abs(dnz)))
        std_mad_nz = float(np.std(dnz)) / max(mad_nz, 1e-9) if mad_nz > 1e-9 else 1.0
        if len(d) >= 4:
            d0 = d[:-1] - float(np.mean(d[:-1]))
            d1 = d[1:] - float(np.mean(d[1:]))
            denom = float(np.linalg.norm(d0) * np.linalg.norm(d1))
            abs_ac1 = abs(float(np.dot(d0, d1) / denom)) if denom > 1e-12 else 0.0
        else:
            abs_ac1 = 0.0
        return nr, sm, std_mad_nz, abs_ac1

    nr_ab, sm_ab, flat_ab, ac_ab = _dir_metrics(cb - slope_ab * ca)
    nr_ba, sm_ba, flat_ba, ac_ba = _dir_metrics(ca - slope_ba * cb)
    return (
        0.5 * (nr_ab + nr_ba),
        min(sm_ab, sm_ba),
        0.5 * (flat_ab + flat_ba),
        0.5 * (ac_ab + ac_ba),
    )


def _highpass_affine_residual(
    a: np.ndarray,
    b: np.ndarray,
    k: int = CLUSTER_DETAIL_HP_K,
    core_q: float = CLUSTER_DETAIL_CORE_QUANTILE,
) -> float:
    """Core-masked symmetric affine-invariant fine-detail mismatch in [0, 1].

    Computes high-pass detail on the unbroken ROI vector (preserving spatial adjacency)
    then evaluates positive-scale projection residual on the active unclipped core so
    outer-ROI zero-clipping from large smooth perturbations (e.g. amp=0.15) does not
    inject spurious high-pass corner energy. Returns 1.0 for flat or inverted detail.
    """
    ha = a - _smooth_1d(a, k)
    hb = b - _smooth_1d(b, k)

    score = 0.5 * (a + b)
    thresh = max(0.02, float(np.quantile(score, core_q)))
    core = (a > 0.005) & (b > 0.005) & (a < 0.995) & (b < 0.995) & (score >= thresh)
    if int(np.sum(core)) >= 8:
        ha = ha[core]
        hb = hb[core]

    na = float(np.linalg.norm(ha))
    nb = float(np.linalg.norm(hb))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    dot_ab = float(np.dot(ha, hb))
    if dot_ab <= 0.0:
        return 1.0
    cos_hp = min(1.0, max(0.0, dot_ab / (na * nb)))
    return float(math.sqrt(max(0.0, 1.0 - cos_hp * cos_hp)))


def residual_kernel_similarity(
    r1: np.ndarray,
    r2: np.ndarray,
    v1: np.ndarray | None = None,
    v2: np.ndarray | None = None,
) -> float:
    """Continuous cliff-free 5-channel similarity kernel in [0, 1] over residuals & raw grids (A3).

    Combines five smooth, zero-cliff signals:
    1. Residual-direction match (`s_res`): catches smooth-noise and correlated clones while
       leaving independent physics/ML models unpenalized when their residuals diverge.
    2. Scale/shrink-invariant affine shape match (`s_aff`): catches shrink-to-mean coalitions
       (`mu + alpha*(base - mu)`) whose raw centered cosine stays near 1.0 even as L1 grows.
    3. Tight raw-space proximity (`s_prox`): catches near-clones at very small L1. The scale is
       deliberately tight: independent physics/ML/iso models routinely sit at L1 ~0.02-0.05 from
       each other, and a wider proximity channel false-flagged them as clones.
    4. Affine-invariant denoised i.i.d.-noise detector (`s_iid`): projects out positive affine
       scaling before testing noise cancellation, active-diff dispersion (`std/MAD`), and lag-1
       autocorrelation (`|ac1|`). Catches pure i.i.d. pixel noise (`uniform`, `Gaussian`, `sign`)
       and hybrid `shrink + i.i.d.` coalitions while leaving spatially structured physical/ML
       differences near zero similarity.
    5. Core-masked fine-detail identity (`s_detail`): smoothing-invariant channel for smooth-noise
       clones (including larger `amp=0.15` fields). Evaluating the high-pass residual on the active
       unclipped core prevents outer-ROI zero-clipping from hiding shared fine structure while
       staying tight enough to avoid false-flagging independent physics models.
    """
    raw_a = v1 if v1 is not None else r1
    raw_b = v2 if v2 is not None else r2
    l1 = float(np.mean(np.abs(raw_a - raw_b)))
    if l1 <= EXACT_CLONE_L1_THRESHOLD:
        return 1.0

    vcos = _centered_cos_pos(raw_a, raw_b)
    rcos = _centered_cos_pos(r1, r2)

    sv_a = _smooth_1d(raw_a, CLUSTER_IID_SMOOTH_K)
    sv_b = _smooth_1d(raw_b, CLUSTER_IID_SMOOTH_K)
    sm_l1 = float(np.mean(np.abs(sv_a - sv_b)))
    sm_vcos = _centered_cos_pos(sv_a, sv_b)

    s_res = max(0.0, min(1.0, (rcos - CLUSTER_RESIDUAL_COS_FLOOR) / CLUSTER_RESIDUAL_COS_SPAN)) * math.exp(
        -sm_l1 / CLUSTER_L1_DECAY_SCALE
    )
    s_aff = max(0.0, min(1.0, (vcos - CLUSTER_AFF_VCOS_FLOOR) / CLUSTER_AFF_VCOS_SPAN)) * math.exp(
        -sm_l1 / CLUSTER_AFF_L1_DECAY_SCALE
    )
    s_prox = math.exp(-((l1 / CLUSTER_PROX_L1_SCALE) ** 2)) * max(
        0.0, min(1.0, (vcos - CLUSTER_PROX_VCOS_FLOOR) / CLUSTER_PROX_VCOS_SPAN)
    )

    aff_iid = _affine_aligned_iid_metrics(raw_a, raw_b, CLUSTER_IID_SMOOTH_K)
    if aff_iid is not None:
        aff_nr, sm_aff_l1, std_mad_nz, abs_ac1 = aff_iid
        w_iid = max(0.0, min(1.0, (CLUSTER_IID_RATIO_CEIL - aff_nr) / CLUSTER_IID_RATIO_SPAN))
        w_flat = max(0.0, min(1.0, (CLUSTER_IID_STDMAD_CEIL - std_mad_nz) / CLUSTER_IID_STDMAD_SPAN))
        w_ac = max(0.0, min(1.0, (CLUSTER_IID_AC1_CEIL - abs_ac1) / CLUSTER_IID_AC1_SPAN))
        s_iid = (
            w_iid
            * w_flat
            * w_ac
            * math.exp(-((sm_aff_l1 / CLUSTER_IID_SM_L1_SCALE) ** 2))
            * max(0.0, min(1.0, (sm_vcos - CLUSTER_IID_VCOS_FLOOR) / CLUSTER_IID_VCOS_SPAN))
        )
    else:
        s_iid = 0.0

    s_detail = 0.0
    if l1 > CLUSTER_DETAIL_L1_FLOOR:
        hp_resid = _highpass_affine_residual(raw_a, raw_b)
        s_detail = min(
            CLUSTER_DETAIL_CAP,
            max(0.0, min(1.0, (CLUSTER_DETAIL_AFFRESID_CEIL - hp_resid) / CLUSTER_DETAIL_AFFRESID_SPAN))
            * max(0.0, min(1.0, (vcos - CLUSTER_DETAIL_VCOS_FLOOR) / CLUSTER_DETAIL_VCOS_SPAN))
            * max(0.0, min(1.0, (l1 - CLUSTER_DETAIL_L1_FLOOR) / CLUSTER_DETAIL_L1_SPAN)),
        )
    return float(max(0.0, min(1.0, max(s_res, s_aff, s_prox, s_iid, s_detail))))


def compute_anti_copy_multipliers(
    roi_vectors: list[np.ndarray],
    latencies_ms: list[float],
    threshold: float = SIMILARITY_COPY_THRESHOLD,
    window_ms: float = SIMULTANEITY_WINDOW_MS,
    baseline_vector: np.ndarray | None = None,
    arrival_times_ms: list[float] | None = None,
) -> list[tuple[float, bool, bool]]:
    """Continuous cliff-free anti-Sybil & soft arrival-ordered cluster sharing (A3 + A4).

    Properties:
    - ZERO threshold cliff: partial cluster mass continuously scales credit.
    - Exact simultaneous clones (`l1 <= EXACT_CLONE_L1_THRESHOLD`) and delayed copies (`late_clone_mass >= 0.85`)
      receive quadratic dilution `1 / cluster_mass^2` (exact `1 / k^2` for `k` simultaneous copies).
    - Non-exact noisy, smooth-noise, and shrink-to-mean coalitions receive `1 / cluster_mass^1.15`,
      keeping total coalition multiplier near `~0.85-1.0` from below (avoiding `0.25-0.42` over-penalty
      and lifting independent honest physics multipliers while ensuring Sybil splitting never pays).
    - NO hard-zero on delayed identical submissions (`> window_ms`); originators keep full `1.0`.
    - Late-arrival amplification is gated by similarity confidence: only high-kernel pairs
      (exact/noisy/shrink/smooth copies) earn the extra penalty. A moderately similar
      independent model that merely arrives later (remote honest physics) keeps simultaneity
      cluster sharing instead of being punished for network position.

    Returns list of (multiplier, sybil_flag, copycat_flag) aligned with inputs.
    """
    m = len(roi_vectors)
    if m == 0:
        return []

    timings = [float(t) for t in (arrival_times_ms if arrival_times_ms is not None else latencies_ms)]
    residuals = [
        (v - baseline_vector) if baseline_vector is not None else (v - float(np.mean(v)))
        for v in roi_vectors
    ]

    kern_mat = [[0.0] * m for _ in range(m)]
    exact_mat = [[False] * m for _ in range(m)]
    for i in range(m):
        kern_mat[i][i] = 1.0
        for j in range(i + 1, m):
            s = pairwise_similarity(roi_vectors[i], roi_vectors[j])
            d = float(np.mean(np.abs(roi_vectors[i] - roi_vectors[j])))
            if d <= EXACT_CLONE_L1_THRESHOLD or (s >= max(threshold, EXACT_CLONE_SIM_THRESHOLD) and d <= 0.015):
                k_val = 1.0
                exact_mat[i][j] = exact_mat[j][i] = (d <= EXACT_CLONE_L1_THRESHOLD)
            else:
                k_val = residual_kernel_similarity(residuals[i], residuals[j], roi_vectors[i], roi_vectors[j])
            kern_mat[i][j] = kern_mat[j][i] = k_val

    results: list[tuple[float, bool, bool]] = []
    for i in range(m):
        cluster_mass = 1.0
        late_clone_mass = 0.0
        has_exact_peer = False

        for j in range(m):
            if i == j:
                continue
            k_val = kern_mat[i][j]
            if k_val <= 1e-6:
                continue
            dt = timings[i] - timings[j]
            if dt < -window_ms:
                # Peer j arrived much later than i -> protect originator i from copycat dilution
                w_arr = 0.0
            elif dt > window_ms:
                # i arrived later than similar peer j -> soft arrival penalty, NEVER hard-zero (A4).
                # Amplification scales with kernel confidence so moderately similar independent
                # models are not punished for arriving later; copies (kernel ~0.8-1.0) keep it all.
                confidence = max(0.0, min(1.0, (k_val - LATE_ARRIVAL_KERNEL_FLOOR) / LATE_ARRIVAL_KERNEL_SPAN))
                w_arr = 1.0 + confidence * min(
                    LATE_ARRIVAL_MAX_PENALTY, (dt - window_ms) / LATE_ARRIVAL_RAMP_MS
                )
                late_clone_mass += k_val
            else:
                w_arr = 1.0
                if exact_mat[i][j]:
                    has_exact_peer = True
            cluster_mass += w_arr * k_val

        copycat_flag = late_clone_mass >= 0.85
        exponent = 2.0 if (has_exact_peer or copycat_flag) else CLUSTER_SOFT_EXPONENT
        mult = float(min(1.0, 1.0 / (cluster_mass ** exponent)))
        sybil_flag = (not copycat_flag) and (cluster_mass > 1.35)
        results.append((mult, sybil_flag, copycat_flag))
    return results


def _weighted_median_grid(stacked: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute exact per-cell weighted median across M grids of shape (M, N, N)."""
    m, h, w = stacked.shape
    flat = stacked.reshape(m, -1)
    order = np.argsort(flat, axis=0)
    sorted_vals = np.take_along_axis(flat, order, axis=0)
    sorted_w = weights[order]
    cum_w = np.cumsum(sorted_w, axis=0)
    idx = np.argmax(cum_w >= 0.5, axis=0)
    med = sorted_vals[idx, np.arange(flat.shape[1])]
    return med.reshape(h, w)


def build_consensus_grid(
    forecasts: Sequence[MinerForecast],
    reputation_weights: dict[int, float],
    fire_grid_t0: list[list[float]] | None = None,
    elevation_grid: list[list[float]] | None = None,
    distance_rates: Sequence[tuple[float, float]] | None = None,
    max_miner_weight: float = CONSENSUS_MAX_MINER_WEIGHT,
    p_max: float = CONSENSUS_P_MAX,
) -> list[list[float]]:
    """Compute robust Reputation-Weighted Consensus Ensemble grid (A5 + B-08 + B-12).

    Hardening invariants:
    - Cold-start (no weighted valid miners) -> calibrated 4-bin climatology baseline.
    - Probability clip `[0.0, p_max]` enforced for ALL counts including single-miner consensus.
    - Anti-Sybil cluster discounting applied to consensus weights before aggregation so 3 identical
      all-ones Sybils cannot outvote honest miners in the weighted median.
    - Trust is computed at CLUSTER level, not miner level: identical Sybils form one effective
      cluster however many UIDs they split across, so a Sybil-only set is trusted exactly like a
      lone miner and the map stays anchored to baseline instead of saturating. Independent
      clusters that agree with each other earn trust quickly, so honest miners with unequal
      reputation still move the map; independent clusters that flatly disagree (attacker
      all-ones vs honest) earn none and the map stays at baseline.
    - Non-lifting weight cap: capping a dominant cluster NEVER lifts a tiny (`w=0.01`) miner's
      weight; capped excess weight anchors to calibrated climatology baseline instead.

    Prerequisite: `fire_grid_t0` (the climatology baseline anchor) is REQUIRED for any
    public-facing consensus. Without it there is nothing to anchor to: weights renormalize
    among miners and a Sybil-only set can saturate the map. The no-baseline path is retained
    only for backward-compatible internal aggregation; production paths (settle/validator)
    always pass `fire_grid_t0`.
    """
    if not forecasts:
        if fire_grid_t0 is not None:
            base = compute_climatology_baseline(fire_grid_t0, elevation_grid, distance_rates)
            n = base.shape[0]
            return [[round(float(base[y, x]), 4) for x in range(n)] for y in range(n)]
        return []

    n = len(fire_grid_t0) if fire_grid_t0 is not None else len(forecasts[0].prob_grid)

    valid_grids: list[np.ndarray] = []
    valid_weights: list[float] = []
    valid_timings: list[float] = []
    for f in forecasts:
        w = max(0.0, float(reputation_weights.get(f.uid, 0.0)))
        if w <= 1e-12:
            continue
        arr = _validate_grid_array(f.prob_grid, n)
        if arr is None:
            continue
        valid_grids.append(arr)
        valid_weights.append(w)
        valid_timings.append(float(f.arrival_ms if f.arrival_ms is not None else f.latency_ms))

    base_grid = (
        compute_climatology_baseline(fire_grid_t0, elevation_grid, distance_rates)
        if fire_grid_t0 is not None
        else None
    )

    # Cold-start: zero trusted reputation -> return calibrated climatology baseline
    if not valid_grids:
        if base_grid is not None:
            return [[round(float(base_grid[y, x]), 4) for x in range(n)] for y in range(n)]
        return [[0.0 for _ in range(n)] for _ in range(n)]

    # Always clip ALL miner grids (including single-miner consensus) to [0.0, p_max]
    stacked = np.array([np.clip(g, 0.0, float(p_max)) for g in valid_grids], dtype=np.float64)
    w_arr = np.asarray(valid_weights, dtype=np.float64)

    # Sybil-proof consensus weight discounting: cluster-identical forecasts share weight (~1/k^2)
    # so 3 identical all-ones Sybils cannot hijack the weighted median!
    if fire_grid_t0 is not None:
        roi = compute_burnable_roi_mask(fire_grid_t0, elevation_grid)
        vecs = [g[roi] for g in stacked]
        bvec = base_grid[roi] if base_grid is not None else None
    else:
        vecs = [g.reshape(-1) for g in stacked]
        bvec = None
    if len(valid_grids) >= 2:
        # Use simultaneous timing (0.0) in consensus so identical Sybils are discounted symmetrically
        ac_cons = compute_anti_copy_multipliers(vecs, [0.0] * len(vecs), baseline_vector=bvec)
        ac_factors = np.array([m for m, _, _ in ac_cons], dtype=np.float64)
        w_arr = w_arr * ac_factors

    w_sum = float(np.sum(w_arr))
    if w_sum <= 1e-12:
        if base_grid is not None:
            return [[round(float(base_grid[y, x]), 4) for x in range(n)] for y in range(n)]
        return [[0.0 for _ in range(n)] for _ in range(n)]
    w_arr = w_arr / w_sum

    # Cluster-level trust + per-cluster cap anchored to calibrated climatology (A5).
    # Miner-level n_eff was Sybil-inflatable: k identical copies renormalized to n_eff=k and
    # outvoted the anchor. Grouping by kernel similarity first makes copies one cluster with
    # one capped share and single-cluster trust, while genuinely independent miners keep
    # separate shares. Agreement between the two largest clusters gates trust so a dominant
    # attacker disagreeing with honest miners cannot move the map, without penalizing an
    # honest majority for a minority Sybil cluster's disagreement.
    anchor_weight = 0.0
    if base_grid is not None:
        m = len(valid_grids)
        parent = list(range(m))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        # Near-baseline forecasts share residual shape (~-baseline) without copying each
        # other, so kernel similarity alone would merge independent honest miners into one
        # cluster. Only merge forecasts that also materially deviate from baseline: those
        # are the ones whose agreement is evidence of a shared (possibly Sybil) source and
        # whose saturation the anchor must bound.
        baseline_dev = [
            float(np.mean(np.abs(vecs[i] - bvec))) if bvec is not None else 1.0 for i in range(m)
        ]
        for i in range(m):
            for j in range(i + 1, m):
                if min(baseline_dev[i], baseline_dev[j]) < CONSENSUS_CLUSTER_MIN_BASELINE_DEV:
                    continue
                d_ij = float(np.mean(np.abs(vecs[i] - vecs[j])))
                if d_ij <= EXACT_CLONE_L1_THRESHOLD:
                    k_ij = 1.0
                else:
                    r_i = vecs[i] - bvec if bvec is not None else vecs[i]
                    r_j = vecs[j] - bvec if bvec is not None else vecs[j]
                    k_ij = residual_kernel_similarity(r_i, r_j, vecs[i], vecs[j])
                if k_ij >= CONSENSUS_CLUSTER_KERNEL_THRESHOLD:
                    parent[find(i)] = find(j)

        clusters: dict[int, list[int]] = {}
        for i in range(m):
            clusters.setdefault(find(i), []).append(i)
        cluster_list = list(clusters.values())
        cluster_shares = np.array(
            [float(np.sum(w_arr[idxs])) for idxs in cluster_list], dtype=np.float64
        )
        n_eff_cluster = 1.0 / max(float(np.sum(cluster_shares * cluster_shares)), 1e-9)
        trust = 1.0 - (1.0 - float(CONSENSUS_TRUST_SINGLE_CLUSTER)) / (n_eff_cluster**2)

        if len(cluster_list) >= 2:
            order = np.argsort(cluster_shares)[::-1]
            top_means = []
            for c_idx in order[:2]:
                idxs = cluster_list[int(c_idx)]
                cw = w_arr[idxs] / max(float(np.sum(w_arr[idxs])), 1e-12)
                top_means.append(np.tensordot(cw, stacked[idxs], axes=(0, 0)))
            top2_l1 = float(np.mean(np.abs(top_means[0] - top_means[1])))
            agreement = max(
                0.0,
                min(
                    1.0,
                    (CONSENSUS_AGREEMENT_L1_ZERO - top2_l1)
                    / max(CONSENSUS_AGREEMENT_L1_ZERO - CONSENSUS_AGREEMENT_L1_FULL, 1e-9),
                ),
            )
            trust *= agreement

        # Per-cluster cap: scale a cluster's members down proportionally, never lift others.
        w_capped = w_arr.copy()
        if 0.0 < max_miner_weight < 1.0:
            for idxs, share in zip(cluster_list, cluster_shares):
                if share > float(max_miner_weight):
                    w_capped[idxs] = w_arr[idxs] * (float(max_miner_weight) / share)
        w_eff = w_capped * trust
        anchor_weight = max(0.0, 1.0 - float(np.sum(w_eff)))
        w_arr = w_eff
    elif len(valid_grids) >= 2 and 0.0 < max_miner_weight < 1.0:
        w_arr = w_arr / float(np.sum(w_arr))

    base_clipped = np.clip(base_grid, 0.0, float(p_max)) if base_grid is not None else None
    total_contributors = len(valid_grids) + (1 if (anchor_weight > 1e-12 and base_clipped is not None) else 0)

    if total_contributors >= 3:
        if anchor_weight > 1e-12 and base_clipped is not None:
            med_stack = np.concatenate([stacked, base_clipped[None, :, :]], axis=0)
            med_w = np.concatenate([w_arr, np.array([anchor_weight], dtype=np.float64)])
            med_w = med_w / float(np.sum(med_w))
            ensemble = _weighted_median_grid(med_stack, med_w)
        else:
            ensemble = _weighted_median_grid(stacked, w_arr / float(np.sum(w_arr)))
    elif len(valid_grids) == 2:
        ensemble = np.tensordot(w_arr, stacked, axes=(0, 0))
        if anchor_weight > 1e-12 and base_clipped is not None:
            ensemble = ensemble + anchor_weight * base_clipped
    else:
        if anchor_weight > 1e-12 and base_clipped is not None:
            ensemble = float(w_arr[0]) * stacked[0] + anchor_weight * base_clipped
        else:
            ensemble = stacked[0]

    if fire_grid_t0 is not None and elevation_grid is not None:
        land = compute_land_mask(fire_grid_t0, elevation_grid)
        ensemble = np.where(land, ensemble, 0.0)

    return [[round(float(ensemble[y, x]), 4) for x in range(n)] for y in range(n)]


def compute_miner_agreement(
    forecasts: Sequence[MinerForecast],
    reputation_weights: dict[int, float],
    consensus_grid: list[list[float]],
) -> float | None:
    """Real weighted pairwise agreement (%) across ALL weighted miners on active zone.

    Returns None when fewer than 2 valid weighted miners contribute (never fabricates 86% or a 50% floor).
    """
    if not consensus_grid:
        return None
    n = len(consensus_grid)
    active_coords = [(y, x) for y in range(n) for x in range(n) if consensus_grid[y][x] >= 0.05]
    if not active_coords:
        return None

    weighted_vecs: list[tuple[float, np.ndarray]] = []
    for fc in forecasts:
        w = max(0.0, float(reputation_weights.get(fc.uid, 0.0)))
        if w <= 0.01:
            continue
        arr = _validate_grid_array(fc.prob_grid, n)
        if arr is None:
            continue
        vec = np.array([arr[y, x] for y, x in active_coords], dtype=np.float64)
        weighted_vecs.append((w, vec))

    if len(weighted_vecs) < 2:
        return None

    pair_w_sum = 0.0
    pair_diff_sum = 0.0
    for i in range(len(weighted_vecs)):
        wi, vi = weighted_vecs[i]
        for j in range(i + 1, len(weighted_vecs)):
            wj, vj = weighted_vecs[j]
            pw = wi * wj
            pair_w_sum += pw
            pair_diff_sum += pw * float(np.mean(np.abs(vi - vj)))

    if pair_w_sum <= 1e-12:
        return None
    mean_abs_diff = pair_diff_sum / pair_w_sum
    return round(max(0.0, min(100.0, (1.0 - mean_abs_diff) * 100.0)), 1)


def _resolve_arrival_timings_ms(forecasts: Sequence[MinerForecast]) -> list[float]:
    """Resolve anti-copy arrival timestamps preserving intra-run monotonic precision
    while ordering cross-run receipts by absolute validator `received_at_utc`.
    """
    raw_arr = [float(f.arrival_ms if f.arrival_ms is not None else f.latency_ms) for f in forecasts]
    if len(forecasts) < 2:
        return raw_arr
    rec_dts: list[datetime] = []
    for f in forecasts:
        if not f.received_at_utc:
            return raw_arr
        try:
            dt = datetime.fromisoformat(str(f.received_at_utc).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            rec_dts.append(dt.astimezone(timezone.utc))
        except Exception:
            return raw_arr
    min_dt = min(rec_dts)
    rec_ms = [(dt - min_dt).total_seconds() * 1000.0 for dt in rec_dts]
    # Single fan-out (all receipts within 5s, bounded by LATENCY_HARD_MS=4s): preserve monotonic arrival_ms
    if max(rec_ms) <= 5000.0:
        return raw_arr
    # Cross-run receipts: cluster into runs separated by >5s, adding run's absolute UTC offset to arrival_ms
    order = sorted(range(len(rec_ms)), key=lambda i: rec_ms[i])
    run_base = [0.0] * len(rec_ms)
    cur_base = rec_ms[order[0]]
    prev_t = cur_base
    for idx in order:
        if rec_ms[idx] - prev_t > 5000.0:
            cur_base = rec_ms[idx]
        run_base[idx] = cur_base
        prev_t = rec_ms[idx]
    return [run_base[i] + raw_arr[i] for i in range(len(forecasts))]


def settle_round(
    challenge: FireChallenge,
    forecasts: Sequence[MinerForecast],
    ground_truth_grid_t1: list[list[float]],
    t1_utc: str,
    prior_ema_scores: dict[int, float],
    cloud_cover_pct: float | None = None,
    commit_block: int | None = None,
    settle_block: int | None = None,
    distance_rates: Sequence[tuple[float, float]] | None = None,
    pooled_stats: dict[int, dict[str, float]] | None = None,
    miner_round_counts: dict[int, int] | None = None,
    expected_uids: Sequence[int] | None = None,
    expected_miner_meta: dict[int, tuple[str, str, str]] | None = None,
    cloud_data_status: str | None = None,
    commit_block_estimated: bool = False,
    settlement_mode: str = "pre_committed",
    reward_enabled: bool = True,
    min_probation_rounds: int | None = None,
) -> tuple[RoundSettlement, dict[int, float]]:
    """Evaluate all miner forecasts against NASA VIIRS T1 truth using strictly proper linear pooled scoring.

    Voided rounds (cloud > 85%, cloud_data_status=='unknown', empty ROI, or zero thermal delta)
    intentionally freeze prior EMA scores unchanged so satellite occlusion never penalizes miners.
    """
    n = int(challenge.grid_size)
    g0 = _validate_grid_array(challenge.fire_grid_t0, n)
    g1 = _validate_grid_array(ground_truth_grid_t1, n)
    if g0 is None:
        raise ValueError(f"Invalid fire_grid_t0 shape or non-finite values (expected {n}x{n})")
    if g1 is None:
        raise ValueError(f"Invalid ground_truth_grid_t1 shape or non-finite values (expected {n}x{n})")

    # §2.11: Handle duplicate UIDs per-miner (drop duplicate entries deterministically; never crash the whole round!)
    seen_uids: set[int] = set()
    unique_forecasts: list[MinerForecast] = []
    for f in forecasts:
        uid_int = int(f.uid)
        if uid_int in seen_uids:
            continue
        seen_uids.add(uid_int)
        unique_forecasts.append(f)

    eff_cloud = challenge.weather.cloud_cover_pct if cloud_cover_pct is None else float(cloud_cover_pct)
    eff_cloud_status = cloud_data_status or getattr(challenge.weather, "cloud_data_status", "observed")

    roi_mask = compute_burnable_roi_mask(challenge.fire_grid_t0, challenge.elevation_grid or None)
    roi_count = int(np.sum(roi_mask))

    t0_cells = int(np.sum(g0 > 0.0))
    t1_cells = int(np.sum(g1 > 0.0))
    newly_ignited = int(np.sum((g0 == 0.0) & (g1 > 0.0)))

    prior_reputation = {int(u): max(0.0, float(v)) for u, v in prior_ema_scores.items()}
    consensus_grid = build_consensus_grid(
        unique_forecasts,
        prior_reputation,
        fire_grid_t0=challenge.fire_grid_t0,
        elevation_grid=challenge.elevation_grid or None,
        distance_rates=distance_rates,
    )

    changed_cells = int(np.sum(np.abs(g1[roi_mask] - g0[roi_mask]) > 0.0)) if roi_count > 0 else 0

    void_reason: str | None = None
    if eff_cloud_status == "unknown":
        void_reason = "Cloud cover unavailable at T1 overpass (status=unknown)"
    elif eff_cloud > CLOUD_VOID_THRESHOLD_PCT:
        void_reason = f"Cloud cover {eff_cloud:.1f}% > {CLOUD_VOID_THRESHOLD_PCT:.0f}% threshold"
    elif roi_count == 0:
        void_reason = "Empty burnable ROI"
    elif changed_cells == 0:
        void_reason = "Zero spread/burnout delta (static thermal anomaly)"

    if void_reason is not None:
        base_grid = compute_climatology_baseline(
            challenge.fire_grid_t0, challenge.elevation_grid or None, distance_rates
        )
        safe_cons = [[round(float(base_grid[y, x]), 4) for x in range(n)] for y in range(n)]
        settlement = RoundSettlement(
            round_id=challenge.round_id,
            cluster_id=challenge.cluster_id,
            region=challenge.region,
            center_lat=challenge.center_lat,
            center_lon=challenge.center_lon,
            t0_utc=challenge.t0_utc,
            t1_utc=t1_utc,
            horizon_hours=challenge.horizon_hours,
            voided=True,
            void_reason=void_reason,
            cloud_cover_pct=eff_cloud,
            cloud_data_status=eff_cloud_status,
            roi_cell_count=roi_count,
            t0_fire_cells=t0_cells,
            t1_fire_cells=t1_cells,
            newly_ignited_cells=newly_ignited,
            static_baseline_brier=0.0,
            static_baseline_logloss=0.0,
            consensus_brier=0.0,
            consensus_skill_vs_static=0.0,
            fire_grid_t0=challenge.fire_grid_t0,
            consensus_prob_grid=safe_cons,
            ground_truth_grid_t1=ground_truth_grid_t1,
            weather=challenge.weather.to_dict(),
            miner_scores=[],
            commit_block=commit_block,
            settle_block=settle_block,
            commit_block_estimated=commit_block_estimated,
            settlement_mode=settlement_mode,
            location_name=challenge.location_name or challenge.region,
        )
        return settlement, dict(prior_ema_scores)

    y_roi = g1[roi_mask]

    # A1: Calibrated 4-bin radial distance climatology baseline over burnable land ROI
    clim_grid = compute_climatology_baseline(
        challenge.fire_grid_t0, challenge.elevation_grid or None, distance_rates
    )
    clim_roi = clim_grid[roi_mask]
    base_brier, base_logloss, base_proper = brier_and_logloss(clim_roi, y_roi)

    cons_roi = np.asarray(consensus_grid, dtype=np.float64)[roi_mask]
    cons_brier, _, _ = brier_and_logloss(cons_roi, y_roi)
    cons_skill = (base_brier - cons_brier) / max(base_brier, BRIER_DENOM_FLOOR)

    # B-08: Validate every forecast grid individually; invalid grids earn 0.0 score & 0.0 round weight
    valid_indices: list[int] = []
    valid_forecasts: list[MinerForecast] = []
    valid_roi_vecs: list[np.ndarray] = []
    valid_latencies: list[float] = []
    grid_arrays: list[np.ndarray | None] = []

    for idx, f in enumerate(unique_forecasts):
        arr = _validate_grid_array(f.prob_grid, n)
        grid_arrays.append(arr)
        if arr is not None:
            valid_indices.append(idx)
            valid_forecasts.append(f)
            valid_roi_vecs.append(arr[roi_mask])
            valid_latencies.append(float(f.latency_ms))

    valid_arrivals = _resolve_arrival_timings_ms(valid_forecasts)
    ac_for_valid = compute_anti_copy_multipliers(
        valid_roi_vecs,
        valid_latencies,
        baseline_vector=clim_roi,
        arrival_times_ms=valid_arrivals,
    )
    anti_copy_map: dict[int, tuple[float, bool, bool]] = {
        idx: ac for idx, ac in zip(valid_indices, ac_for_valid)
    }

    denom_proper_round = max(base_proper, LOSS_DENOM_FLOOR)
    denom_brier_round = max(base_brier, BRIER_DENOM_FLOOR)

    updated_ema = dict(prior_ema_scores)
    present_uids = {int(f.uid) for f in unique_forecasts}
    all_tracked_uids = (
        set(updated_ema.keys())
        | set(int(u) for u in (expected_uids or []))
        | (set(int(u) for u in pooled_stats.keys()) if pooled_stats is not None else set())
    )
    if reward_enabled:
        # A5 + anti-cherry-picking: absent tracked miners decay EMA AND accrue a modest negative
        # proper-loss & 0-credit penalty in pooled_stats so skipping hard rounds never pays.
        for uid in all_tracked_uids:
            if uid in present_uids:
                continue
            if uid in updated_ema:
                decayed = float(updated_ema[uid]) * EMA_ABSENT_DECAY
                updated_ema[uid] = 0.0 if decayed < 1e-5 else decayed
            if pooled_stats is not None and uid in pooled_stats:
                ps_abs = pooled_stats[uid]
                ps_abs["proper_gain_sum"] = (
                    ps_abs.get("proper_gain_sum", 0.0) * EMA_POOLED_DECAY
                    - ABSENT_PROPER_PENALTY_FRAC * denom_proper_round
                )
                ps_abs["base_proper_sum"] = ps_abs.get("base_proper_sum", 0.0) * EMA_POOLED_DECAY + denom_proper_round
                ps_abs["brier_gain_sum"] = (
                    ps_abs.get("brier_gain_sum", 0.0) * EMA_POOLED_DECAY
                    - ABSENT_PROPER_PENALTY_FRAC * denom_brier_round
                )
                ps_abs["base_brier_sum"] = ps_abs.get("base_brier_sum", 0.0) * EMA_POOLED_DECAY + denom_brier_round
                ps_abs["credit_mult_sum"] = ps_abs.get("credit_mult_sum", 0.0) * EMA_POOLED_DECAY
                ps_abs["credit_weight_sum"] = ps_abs.get("credit_weight_sum", 0.0) * EMA_POOLED_DECAY + 1.0

    probation_target = (
        int(min_probation_rounds)
        if min_probation_rounds is not None
        else (NEWCOMER_PROBATION_ROUNDS if (miner_round_counts is not None or pooled_stats is not None) else 1)
    )

    invalid_uids: set[int] = set()
    raw_round_scores: list[tuple[MinerForecast, float, float, float, float, float, float, bool, bool, float]] = []

    for idx, f in enumerate(unique_forecasts):
        uid = int(f.uid)
        arr = grid_arrays[idx]
        if reward_enabled and miner_round_counts is not None:
            miner_round_counts[uid] = int(miner_round_counts.get(uid, 0)) + 1
        rounds_seen = int(miner_round_counts.get(uid, 1)) if miner_round_counts is not None else 1

        if arr is None:
            invalid_uids.add(uid)
            if reward_enabled:
                prev_ema = max(0.0, float(updated_ema.get(uid, 0.0)))
                updated_ema[uid] = EMA_COLLAPSE_KEEP * prev_ema
                if updated_ema[uid] < 1e-4:
                    updated_ema[uid] = 0.0
            raw_round_scores.append((f, 1.0, 10.0, 1.0, -1.0, 0.0, 0.0, False, False, 0.0))
            continue

        v_roi = arr[roi_mask]
        ac_mult, sybil_flag, copycat_flag = anti_copy_map[idx]
        t_mult = timeliness_multiplier(float(f.latency_ms))

        brier, logloss, proper_loss = brier_and_logloss(v_roi, y_roi)

        # A2: Linear loss improvement (strictly proper, no per-round ratio blow-up, no ** 1.5!)
        proper_gain = base_proper - proper_loss
        brier_gain = base_brier - brier

        denom_proper = max(base_proper, LOSS_DENOM_FLOOR)
        denom_brier = max(base_brier, BRIER_DENOM_FLOOR)
        round_proper_skill = proper_gain / denom_proper

        credit_mult = t_mult * ac_mult

        if not reward_enabled:
            # Historical bootstrap / diagnostic settlement: compute honest metrics, ZERO reward/EMA change (B-01)
            raw_round_scores.append(
                (f, brier, logloss, proper_loss, round_proper_skill, t_mult, ac_mult, sybil_flag, copycat_flag, 0.0)
            )
            continue

        if pooled_stats is not None:
            ps = pooled_stats.setdefault(
                uid,
                {
                    "proper_gain_sum": 0.0,
                    "base_proper_sum": 0.0,
                    "brier_gain_sum": 0.0,
                    "base_brier_sum": 0.0,
                    "brier_sum": 0.0,
                    "brier_count": 0.0,
                    "credit_mult_sum": 0.0,
                    "credit_weight_sum": 0.0,
                    "recent_gain_ema": 0.0,
                    "recent_base_ema": 0.0,
                    "rounds": 0.0,
                },
            )
            # Rolling strictly proper linear pooling + fast-adapting recent proper-loss EMA (stops reputation banking)
            ps["proper_gain_sum"] = ps.get("proper_gain_sum", 0.0) * EMA_POOLED_DECAY + proper_gain
            ps["base_proper_sum"] = ps.get("base_proper_sum", 0.0) * EMA_POOLED_DECAY + denom_proper
            ps["brier_gain_sum"] = ps.get("brier_gain_sum", 0.0) * EMA_POOLED_DECAY + brier_gain
            ps["base_brier_sum"] = ps.get("base_brier_sum", 0.0) * EMA_POOLED_DECAY + denom_brier
            ps["brier_sum"] = ps.get("brier_sum", 0.0) * EMA_POOLED_DECAY + float(brier)
            ps["brier_count"] = ps.get("brier_count", 0.0) * EMA_POOLED_DECAY + 1.0
            ps["credit_mult_sum"] = ps.get("credit_mult_sum", 0.0) * EMA_POOLED_DECAY + credit_mult
            ps["credit_weight_sum"] = ps.get("credit_weight_sum", 0.0) * EMA_POOLED_DECAY + 1.0
            ps["recent_gain_ema"] = ps.get("recent_gain_ema", 0.0) * 0.75 + proper_gain
            ps["recent_base_ema"] = ps.get("recent_base_ema", 0.0) * 0.75 + denom_proper
            ps["rounds"] = ps.get("rounds", 0.0) + 1.0
            eff_rounds = int(round(ps["rounds"]))

            pooled_eff_skill = ps["proper_gain_sum"] / max(ps["base_proper_sum"], LOSS_DENOM_FLOOR)
            recent_eff_skill = ps["recent_gain_ema"] / max(ps["recent_base_ema"], LOSS_DENOM_FLOOR)
            avg_credit_mult = ps["credit_mult_sum"] / max(ps["credit_weight_sum"], 1.0)
            payout_mult = credit_mult if credit_mult <= 0.0 else min(credit_mult, avg_credit_mult)
        else:
            eff_rounds = rounds_seen
            pooled_eff_skill = round_proper_skill
            recent_eff_skill = round_proper_skill
            payout_mult = credit_mult

        in_probation = eff_rounds < probation_target
        abs_loss_worsening = proper_loss - base_proper
        is_flat_degenerate = (float(np.std(v_roi)) < 0.015) and (round_proper_skill < 0.0)
        severe_collapse = (
            ((round_proper_skill <= EMA_COLLAPSE_SKILL_CUT) and (abs_loss_worsening >= 0.035))
            or is_flat_degenerate
        )
        moderate_collapse = (
            ((round_proper_skill < EMA_COLLAPSE_SKILL_WARN) and (abs_loss_worsening >= 0.025))
            or (eff_rounds >= probation_target and recent_eff_skill < -0.15)
        )

        if in_probation or pooled_eff_skill < MIN_SKILL_GATE or credit_mult <= 0.0 or severe_collapse or moderate_collapse:
            round_score = 0.0
        else:
            round_score = float(pooled_eff_skill * payout_mult)

        # A5 + A2: Newcomer starts from prev_ema = 0.0, zero during probation, ramps post-probation
        is_newcomer = uid not in prior_ema_scores
        prev_ema = 0.0 if is_newcomer else max(0.0, float(updated_ema.get(uid, 0.0)))
        if in_probation:
            new_ema = 0.0
        elif severe_collapse:
            # Severe collapse or flat degenerate forecast (e.g., switching to uniform 0.02): cut banked EMA
            new_ema = 0.0
        elif moderate_collapse:
            new_ema = prev_ema * EMA_COLLAPSE_KEEP
        else:
            post_prob_rounds = max(1, eff_rounds - probation_target + 1)
            ramp = (
                min(1.0, post_prob_rounds / float(NEWCOMER_RAMP_ROUNDS))
                if (miner_round_counts is not None or pooled_stats is not None)
                else 1.0
            )
            target_score = round_score * ramp
            new_ema = EMA_ALPHA * target_score + (1.0 - EMA_ALPHA) * prev_ema
        if round_score == 0.0 and new_ema < 1e-4:
            new_ema = 0.0
        updated_ema[uid] = new_ema

        raw_round_scores.append(
            (
                f,
                brier,
                logloss,
                proper_loss,
                round_proper_skill,
                t_mult,
                ac_mult,
                sybil_flag,
                copycat_flag,
                round_score,
            )
        )

    # §2.11: Invalid-grid miners MUST get normalized_weight == 0.0 on this round (never retain 47%!)
    if reward_enabled:
        ema_total = sum(
            max(0.0, float(updated_ema.get(int(f.uid), 0.0)))
            for f in unique_forecasts
            if int(f.uid) not in invalid_uids
        )
    else:
        ema_total = 0.0

    details: list[MinerScoreDetail] = []
    for f, brier, logloss, proper_loss, proper_skill, t_mult, ac_mult, sybil_flag, copycat_flag, round_score in raw_round_scores:
        uid_i = int(f.uid)
        ema_val = max(0.0, float(updated_ema.get(uid_i, 0.0))) if reward_enabled else 0.0
        norm_w = (ema_val / ema_total) if (reward_enabled and uid_i not in invalid_uids and ema_total > 1e-12) else 0.0
        details.append(
            MinerScoreDetail(
                uid=uid_i,
                hotkey=f.hotkey,
                miner_name=f.miner_name,
                model_family=f.model_family,
                brier_score=brier,
                log_loss=logloss,
                proper_loss=proper_loss,
                skill_vs_static=proper_skill,
                timeliness_mult=t_mult,
                anti_copy_mult=ac_mult,
                sybil_flag=sybil_flag,
                copycat_flag=copycat_flag,
                final_round_score=round_score,
                ema_score=ema_val,
                normalized_weight=norm_w,
                latency_ms=float(f.latency_ms),
                commitment_hash=f.commitment_hash,
                source=f.source,
            )
        )

    # B-02: Emit explicit source='missing' entries for expected registered UIDs that did not respond
    if expected_uids:
        meta_map = expected_miner_meta or {}
        for uid in sorted(set(int(u) for u in expected_uids)):
            if uid in present_uids:
                continue
            hk, mname, mfam = meta_map.get(uid, ("", f"Miner-{uid}", "Registered Miner"))
            ema_val = max(0.0, float(updated_ema.get(uid, 0.0))) if reward_enabled else 0.0
            details.append(
                MinerScoreDetail(
                    uid=uid,
                    hotkey=hk,
                    miner_name=mname,
                    model_family=mfam,
                    brier_score=1.0,
                    log_loss=10.0,
                    proper_loss=1.0,
                    skill_vs_static=-1.0,
                    timeliness_mult=0.0,
                    anti_copy_mult=0.0,
                    sybil_flag=False,
                    copycat_flag=False,
                    final_round_score=0.0,
                    ema_score=ema_val,
                    normalized_weight=0.0,
                    latency_ms=LATENCY_HARD_MS,
                    commitment_hash="",
                    source="missing",
                )
            )

    settlement = RoundSettlement(
        round_id=challenge.round_id,
        cluster_id=challenge.cluster_id,
        region=challenge.region,
        center_lat=challenge.center_lat,
        center_lon=challenge.center_lon,
        t0_utc=challenge.t0_utc,
        t1_utc=t1_utc,
        horizon_hours=challenge.horizon_hours,
        voided=False,
        void_reason=None,
        cloud_cover_pct=eff_cloud,
        cloud_data_status=eff_cloud_status,
        roi_cell_count=roi_count,
        t0_fire_cells=t0_cells,
        t1_fire_cells=t1_cells,
        newly_ignited_cells=newly_ignited,
        static_baseline_brier=base_brier,
        static_baseline_logloss=base_logloss,
        consensus_brier=cons_brier,
        consensus_skill_vs_static=cons_skill,
        fire_grid_t0=challenge.fire_grid_t0,
        consensus_prob_grid=consensus_grid,
        ground_truth_grid_t1=ground_truth_grid_t1,
        weather=challenge.weather.to_dict(),
        miner_scores=details,
        commit_block=commit_block,
        settle_block=settle_block,
        commit_block_estimated=commit_block_estimated,
        settlement_mode=settlement_mode,
        location_name=challenge.location_name or challenge.region,
    )
    return settlement, updated_ema


def evaluate_pooled_linear_reward(
    probs_per_round: Sequence[np.ndarray],
    truths_per_round: Sequence[np.ndarray],
    baselines_per_round: Sequence[np.ndarray],
) -> tuple[float, float]:
    """Pure mathematical helper computing pooled linear proper gain & gated pooled skill (A2)."""
    gain_sum = 0.0
    base_sum = 0.0
    for p, y, b in zip(probs_per_round, truths_per_round, baselines_per_round):
        _, _, mp = brier_and_logloss(p, y)
        _, _, bp = brier_and_logloss(b, y)
        gain_sum += (bp - mp)
        base_sum += max(bp, LOSS_DENOM_FLOOR)
    proper_skill = gain_sum / max(base_sum, LOSS_DENOM_FLOOR)
    gated = proper_skill if proper_skill >= MIN_SKILL_GATE else 0.0
    return float(proper_skill), float(gated)
