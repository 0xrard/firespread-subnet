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
from typing import Any, Sequence

import numpy as np

from firespread.config import (
    BRIER_DENOM_FLOOR,
    BRIER_WEIGHT,
    CLIMATOLOGY_PRIOR_BINS,
    CLOUD_VOID_THRESHOLD_PCT,
    CLUSTER_KERNEL_FLOOR,
    CONSENSUS_MAX_MINER_WEIGHT,
    CONSENSUS_P_MAX,
    EMA_ABSENT_DECAY,
    EMA_ALPHA,
    EXACT_CLONE_L1_THRESHOLD,
    EXACT_CLONE_SIM_THRESHOLD,
    LATENCY_HARD_MS,
    LATENCY_SOFT_MS,
    LOGLOSS_WEIGHT,
    LOSS_DENOM_FLOOR,
    MIN_SKILL_GATE,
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
    """Compute calibrated distance-binned climatology probability grid (masked to burnable land)."""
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
    prior_strength: float = 40.0,
) -> tuple[tuple[float, float], ...]:
    """Walk-forward Empirical-Bayes calibration of climatology bin rates from PRIOR settled rounds."""
    edges = [b[0] for b in CLIMATOLOGY_PRIOR_BINS]
    priors = [b[1] for b in CLIMATOLOGY_PRIOR_BINS]
    pos_counts = [0.0] * len(edges)
    tot_counts = [0.0] * len(edges)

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
                tot_counts[idx] += cnt
                pos_counts[idx] += float(np.sum(y[m] > 0.0))

    fitted: list[tuple[float, float]] = []
    for idx, (edge, prior_p) in enumerate(zip(edges, priors)):
        p_hat = (pos_counts[idx] + prior_strength * prior_p) / (tot_counts[idx] + prior_strength)
        fitted.append((edge, round(float(np.clip(p_hat, 0.002, 0.85)), 5)))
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


def residual_kernel_similarity(r1: np.ndarray, r2: np.ndarray) -> float:
    """Smooth similarity kernel over forecast residuals (forecast - climatology_baseline).

    Catches noisy clones (uniform noise ±0.03), affine shifts/scalings, and shrinkage
    without relying on a brittle sharp threshold cliff.
    """
    res_l1 = float(np.mean(np.abs(r1 - r2)))
    c1 = r1 - float(np.mean(r1))
    c2 = r2 - float(np.mean(r2))
    n1 = float(np.linalg.norm(c1))
    n2 = float(np.linalg.norm(c2))
    if n1 < 1e-9 and n2 < 1e-9:
        cos_sim = 1.0
    elif n1 < 1e-9 or n2 < 1e-9:
        cos_sim = 0.0
    else:
        cos_sim = max(0.0, float(np.dot(c1, c2) / (n1 * n2)))

    rbf_l1 = math.exp(-res_l1 / 0.055)
    cos_decay = cos_sim * math.exp(-res_l1 / 0.16)
    return float(max(0.0, min(1.0, 0.35 * rbf_l1 + 0.65 * cos_decay)))


def compute_anti_copy_multipliers(
    roi_vectors: list[np.ndarray],
    latencies_ms: list[float],
    threshold: float = SIMILARITY_COPY_THRESHOLD,
    window_ms: float = SIMULTANEITY_WINDOW_MS,
    baseline_vector: np.ndarray | None = None,
    arrival_times_ms: list[float] | None = None,
) -> list[tuple[float, bool, bool]]:
    """Structural cluster-sharing anti-Sybil & arrival-ordered copycat defense (A3 + A4).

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

    exact_sim = [[0.0] * m for _ in range(m)]
    l1_mat = [[0.0] * m for _ in range(m)]
    kern_mat = [[0.0] * m for _ in range(m)]
    for i in range(m):
        exact_sim[i][i] = 1.0
        kern_mat[i][i] = 1.0
        for j in range(i + 1, m):
            s = pairwise_similarity(roi_vectors[i], roi_vectors[j])
            d = float(np.mean(np.abs(roi_vectors[i] - roi_vectors[j])))
            k_val = residual_kernel_similarity(residuals[i], residuals[j])
            exact_sim[i][j] = exact_sim[j][i] = s
            l1_mat[i][j] = l1_mat[j][i] = d
            kern_mat[i][j] = kern_mat[j][i] = k_val

    results: list[tuple[float, bool, bool]] = []
    for i in range(m):
        earlier_exact = 0
        simultaneous_exact = 0
        cluster_mass = 1.0
        noisy_peers = 0

        for j in range(m):
            if i == j:
                continue
            is_exact = (exact_sim[i][j] >= max(threshold, EXACT_CLONE_SIM_THRESHOLD)) or (
                l1_mat[i][j] <= EXACT_CLONE_L1_THRESHOLD
            )
            dt = timings[i] - timings[j]
            if is_exact:
                if dt > window_ms:
                    earlier_exact += 1
                elif abs(dt) <= window_ms:
                    simultaneous_exact += 1
                    cluster_mass += 1.0
                # If dt < -window_ms, peer j arrived much LATER than i and is zeroed as a delayed copycat;
                # never penalize the earlier originator i for a copycat stealing its forecast later.
            else:
                k_val = kern_mat[i][j]
                if k_val >= 0.73:
                    # High residual-kernel similarity -> soft cluster sharing (catches noise/shift/affine/shrink clones)
                    cluster_mass += k_val
                    noisy_peers += 1
                elif k_val >= CLUSTER_KERNEL_FLOOR:
                    eff_k = (k_val - CLUSTER_KERNEL_FLOOR) / (0.73 - CLUSTER_KERNEL_FLOOR)
                    cluster_mass += 0.10 * eff_k

        if earlier_exact > 0:
            results.append((0.0, False, True))
        elif simultaneous_exact > 0 and noisy_peers == 0 and abs(cluster_mass - (1 + simultaneous_exact)) < 0.25:
            k = 1 + simultaneous_exact
            results.append((1.0 / (k * k), True, False))
        elif noisy_peers > 0 or simultaneous_exact > 0:
            mult = 1.0 / (cluster_mass ** 1.35)
            results.append((float(min(1.0, mult)), True, False))
        else:
            results.append((1.0, False, False))
    return results


def _weighted_median_grid(stacked: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute exact per-cell weighted median across M miner grids of shape (M, N, N)."""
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
    """Compute robust Reputation-Weighted Consensus Ensemble grid (A5 + B-08 + B-12)."""
    if not forecasts:
        if fire_grid_t0 is not None:
            base = compute_climatology_baseline(fire_grid_t0, elevation_grid, distance_rates)
            n = base.shape[0]
            return [[round(float(base[y, x]), 4) for x in range(n)] for y in range(n)]
        return []

    n = len(fire_grid_t0) if fire_grid_t0 is not None else len(forecasts[0].prob_grid)

    valid_grids: list[np.ndarray] = []
    valid_weights: list[float] = []
    for f in forecasts:
        w = max(0.0, float(reputation_weights.get(f.uid, 0.0)))
        if w <= 1e-12:
            continue
        arr = _validate_grid_array(f.prob_grid, n)
        if arr is None:
            continue
        valid_grids.append(arr)
        valid_weights.append(w)

    # Cold-start: zero trusted reputation -> return calibrated climatology baseline (never uniform!)
    if not valid_grids:
        if fire_grid_t0 is not None:
            base = compute_climatology_baseline(fire_grid_t0, elevation_grid, distance_rates)
            return [[round(float(base[y, x]), 4) for x in range(n)] for y in range(n)]
        return [[0.0 for _ in range(n)] for _ in range(n)]

    w_arr = np.asarray(valid_weights, dtype=np.float64)
    w_arr = w_arr / float(np.sum(w_arr))

    # Enforce per-miner weight cap when >= 2 weighted miners participate
    if len(valid_grids) >= 2 and 0.0 < max_miner_weight < 1.0:
        cap = max(max_miner_weight, 1.0 / len(valid_grids))
        for _ in range(8):
            excess = np.maximum(0.0, w_arr - cap)
            if float(np.sum(excess)) <= 1e-12:
                break
            w_arr = np.minimum(w_arr, cap)
            room = np.maximum(0.0, cap - w_arr)
            room_sum = float(np.sum(room))
            if room_sum <= 1e-12:
                break
            w_arr += room * (float(np.sum(excess)) / room_sum)
        w_arr = w_arr / float(np.sum(w_arr))

    clip_hi = 1.0 if len(valid_grids) == 1 else float(p_max)
    stacked = np.array([np.clip(g, 0.0, clip_hi) for g in valid_grids], dtype=np.float64)

    if len(valid_grids) >= 3:
        ensemble = _weighted_median_grid(stacked, w_arr)
    else:
        ensemble = np.tensordot(w_arr, stacked, axes=(0, 0))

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
    cloud_data_status: str | None = None,
    commit_block_estimated: bool = False,
    settlement_mode: str = "pre_committed",
) -> tuple[RoundSettlement, dict[int, float]]:
    """Evaluate all miner forecasts against NASA VIIRS T1 truth using strictly proper linear pooled scoring."""
    n = int(challenge.grid_size)
    g0 = _validate_grid_array(challenge.fire_grid_t0, n)
    g1 = _validate_grid_array(ground_truth_grid_t1, n)
    if g0 is None:
        raise ValueError(f"Invalid fire_grid_t0 shape or non-finite values (expected {n}x{n})")
    if g1 is None:
        raise ValueError(f"Invalid ground_truth_grid_t1 shape or non-finite values (expected {n}x{n})")

    # B-08: Reject duplicate UIDs deterministically before scoring
    seen_uids: set[int] = set()
    unique_forecasts: list[MinerForecast] = []
    for f in forecasts:
        uid_int = int(f.uid)
        if uid_int in seen_uids:
            raise ValueError(f"Duplicate UID {uid_int} in forecasts for round {challenge.round_id}")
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

    # A1: Calibrated distance-binned climatology baseline over burnable land ROI
    clim_grid = compute_climatology_baseline(
        challenge.fire_grid_t0, challenge.elevation_grid or None, distance_rates
    )
    clim_roi = clim_grid[roi_mask]
    base_brier, base_logloss, base_proper = brier_and_logloss(clim_roi, y_roi)

    cons_roi = np.asarray(consensus_grid, dtype=np.float64)[roi_mask]
    cons_brier, _, _ = brier_and_logloss(cons_roi, y_roi)
    cons_skill = (base_brier - cons_brier) / max(base_brier, BRIER_DENOM_FLOOR)

    # B-08: Validate every forecast grid individually; invalid grids earn 0.0 without crashing settlement
    valid_indices: list[int] = []
    valid_roi_vecs: list[np.ndarray] = []
    valid_latencies: list[float] = []
    valid_arrivals: list[float] = []
    grid_arrays: list[np.ndarray | None] = []

    for idx, f in enumerate(unique_forecasts):
        arr = _validate_grid_array(f.prob_grid, n)
        grid_arrays.append(arr)
        if arr is not None:
            valid_indices.append(idx)
            valid_roi_vecs.append(arr[roi_mask])
            valid_latencies.append(float(f.latency_ms))
            valid_arrivals.append(float(f.arrival_ms if f.arrival_ms is not None else f.latency_ms))

    ac_for_valid = compute_anti_copy_multipliers(
        valid_roi_vecs,
        valid_latencies,
        baseline_vector=clim_roi,
        arrival_times_ms=valid_arrivals,
    )
    anti_copy_map: dict[int, tuple[float, bool, bool]] = {
        idx: ac for idx, ac in zip(valid_indices, ac_for_valid)
    }

    updated_ema = dict(prior_ema_scores)
    # A5: Decay EMA for absent miners on non-void rounds
    present_uids = {int(f.uid) for f in unique_forecasts}
    all_tracked_uids = set(updated_ema.keys()) | set(int(u) for u in (expected_uids or []))
    for uid in all_tracked_uids:
        if uid not in present_uids and uid in updated_ema:
            decayed = float(updated_ema[uid]) * EMA_ABSENT_DECAY
            updated_ema[uid] = 0.0 if decayed < 1e-5 else decayed
            if pooled_stats is not None and uid in pooled_stats:
                for k in ("proper_gain_sum", "base_proper_sum", "brier_gain_sum", "base_brier_sum"):
                    pooled_stats[uid][k] = pooled_stats[uid].get(k, 0.0) * EMA_ABSENT_DECAY

    raw_round_scores: list[tuple[MinerForecast, float, float, float, float, float, float, bool, bool, float]] = []

    for idx, f in enumerate(unique_forecasts):
        uid = int(f.uid)
        arr = grid_arrays[idx]
        if miner_round_counts is not None:
            miner_round_counts[uid] = int(miner_round_counts.get(uid, 0)) + 1
        rounds_seen = int(miner_round_counts.get(uid, 1)) if miner_round_counts is not None else 1

        if arr is None:
            prev_ema = max(0.0, float(updated_ema.get(uid, 0.0)))
            updated_ema[uid] = (1.0 - EMA_ALPHA) * prev_ema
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
        round_brier_skill = brier_gain / denom_brier

        credit_mult = t_mult * ac_mult

        if pooled_stats is not None:
            ps = pooled_stats.setdefault(
                uid,
                {
                    "proper_gain_sum": 0.0,
                    "base_proper_sum": 0.0,
                    "brier_gain_sum": 0.0,
                    "base_brier_sum": 0.0,
                    "credit_mult_sum": 0.0,
                    "rounds": 0.0,
                },
            )
            ps["proper_gain_sum"] += proper_gain
            ps["base_proper_sum"] += denom_proper
            ps["brier_gain_sum"] += brier_gain
            ps["base_brier_sum"] += denom_brier
            ps["credit_mult_sum"] = ps.get("credit_mult_sum", 0.0) + credit_mult
            ps["rounds"] += 1.0

            pooled_eff_skill = ps["proper_gain_sum"] / max(ps["base_proper_sum"], LOSS_DENOM_FLOOR)
            avg_credit_mult = ps["credit_mult_sum"] / max(ps["rounds"], 1.0)
            payout_mult = credit_mult if credit_mult <= 0.0 else avg_credit_mult
        else:
            pooled_eff_skill = proper_gain / denom_proper
            payout_mult = credit_mult

        if pooled_eff_skill < MIN_SKILL_GATE or credit_mult <= 0.0:
            round_score = 0.0
        else:
            round_score = float(pooled_eff_skill * payout_mult)

        # A5: Newcomer starts from prev_ema = 0.0 (never round_score!) and ramps over NEWCOMER_RAMP_ROUNDS
        is_newcomer = uid not in prior_ema_scores
        prev_ema = 0.0 if is_newcomer else max(0.0, float(updated_ema.get(uid, 0.0)))
        ramp = min(1.0, rounds_seen / float(NEWCOMER_RAMP_ROUNDS)) if miner_round_counts is not None else 1.0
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
                proper_gain / denom_proper,
                t_mult,
                ac_mult,
                sybil_flag,
                copycat_flag,
                round_score,
            )
        )

    ema_total = sum(max(0.0, float(updated_ema.get(int(f.uid), 0.0))) for f in unique_forecasts)
    details: list[MinerScoreDetail] = []
    for f, brier, logloss, proper_loss, proper_skill, t_mult, ac_mult, sybil_flag, copycat_flag, round_score in raw_round_scores:
        ema_val = max(0.0, float(updated_ema.get(int(f.uid), 0.0)))
        norm_w = (ema_val / ema_total) if ema_total > 1e-12 else 0.0
        details.append(
            MinerScoreDetail(
                uid=int(f.uid),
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
