"""FireSpread Incentive Mechanism — Proper Scoring, Anti-Static Gate, Anti-Sybil/Copycat & EMA.

Designed to satisfy Bittensor Track 1 Incentive Mechanism criteria:
1. Strictly Proper Scoring Rule (0.60 Brier + 0.40 scaled Log-Loss) over active <=5km ROI.
2. Anti-Static Skill Gate: miners must strictly beat the static-persistence baseline or earn 0.0.
3. Originator Protection & Quadratic Sybil Dilution against copycats and cloned hotkeys.
4. Cloud-Aware Voiding (>85% cloud cover) so obscured satellite passes never penalize honest miners.
5. Reputation-Weighted Consensus Ensemble that automatically zeros out lazy/adversarial miners.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from firespread.config import (
    BRIER_WEIGHT,
    CLOUD_VOID_THRESHOLD_PCT,
    EMA_ALPHA,
    LATENCY_HARD_MS,
    LATENCY_SOFT_MS,
    LOGLOSS_WEIGHT,
    MIN_SKILL_GATE,
    PROB_CLIP_EPS,
    SIMILARITY_COPY_THRESHOLD,
    SIMULTANEITY_WINDOW_MS,
)
from firespread.data.grid import compute_roi_mask
from firespread.protocol import FireChallenge, MinerForecast, MinerScoreDetail, RoundSettlement


def brier_and_logloss(probs: np.ndarray, targets: np.ndarray) -> tuple[float, float, float]:
    """Compute Brier score, Log-Loss, and composite Proper Loss on 1D ROI vectors."""
    p = np.clip(probs.astype(np.float64), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
    y = targets.astype(np.float64)
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    # Scale logloss by 1/ln(2) so uniform p=0.5 yields 1.0; keeps Brier & LogLoss balanced
    proper_loss = BRIER_WEIGHT * brier + LOGLOSS_WEIGHT * (logloss / math.log(2.0))
    return brier, logloss, proper_loss


def timeliness_multiplier(latency_ms: float) -> float:
    """Full 1.0 credit <= 1500ms, linear decay to 0.5 at 4000ms, 0.0 above hard timeout."""
    if latency_ms <= LATENCY_SOFT_MS:
        return 1.0
    if latency_ms > LATENCY_HARD_MS:
        return 0.0
    frac = (latency_ms - LATENCY_SOFT_MS) / (LATENCY_HARD_MS - LATENCY_SOFT_MS)
    return 1.0 - 0.5 * frac


def pairwise_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Hybrid L1 + centered cosine similarity in [0, 1] for detecting Sybil clones & copycats."""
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


def compute_anti_copy_multipliers(
    roi_vectors: list[np.ndarray],
    latencies_ms: list[float],
    threshold: float = SIMILARITY_COPY_THRESHOLD,
    window_ms: float = SIMULTANEITY_WINDOW_MS,
) -> list[tuple[float, bool, bool]]:
    """Detect delayed copycats (hard 0.0) and simultaneous Sybil clones (1 / k^2 dilution).

    Returns list of (multiplier, sybil_flag, copycat_flag) aligned with inputs.
    """
    m = len(roi_vectors)
    results: list[tuple[float, bool, bool]] = []
    for i in range(m):
        earlier_similar = 0
        simultaneous_similar = 0
        for j in range(m):
            if i == j:
                continue
            sim = pairwise_similarity(roi_vectors[i], roi_vectors[j])
            l1_dist = float(np.mean(np.abs(roi_vectors[i] - roi_vectors[j])))
            if sim >= threshold or l1_dist <= 0.004:
                dt = latencies_ms[i] - latencies_ms[j]
                if dt > window_ms:
                    earlier_similar += 1
                elif abs(dt) <= window_ms:
                    simultaneous_similar += 1

        if earlier_similar > 0:
            # Arrived after an earlier identical forecast -> Copycat penalty (hard 0.0)
            results.append((0.0, False, True))
        elif simultaneous_similar > 0:
            # Identical forecasts arriving together -> Quadratic Sybil dilution 1 / k^2
            k = 1 + simultaneous_similar
            results.append((1.0 / (k * k), True, False))
        else:
            results.append((1.0, False, False))
    return results


def build_consensus_grid(
    forecasts: Sequence[MinerForecast],
    reputation_weights: dict[int, float],
) -> list[list[float]]:
    """Compute Reputation-Weighted Consensus Ensemble grid (lazy/0-weight miners auto-ignored)."""
    if not forecasts:
        return []
    n = len(forecasts[0].prob_grid)
    weights = np.array([max(0.0, float(reputation_weights.get(f.uid, 0.0))) for f in forecasts], dtype=np.float64)
    if float(np.sum(weights)) <= 1e-12:
        # Cold-start bootstrap before first settlement: uniform across responding miners
        weights = np.ones(len(forecasts), dtype=np.float64)
    weights = weights / float(np.sum(weights))

    stacked = np.array([np.clip(np.asarray(f.prob_grid, dtype=np.float64), 0.0, 1.0) for f in forecasts])
    ensemble = np.tensordot(weights, stacked, axes=(0, 0))
    return [[round(float(ensemble[y, x]), 4) for x in range(n)] for y in range(n)]


def settle_round(
    challenge: FireChallenge,
    forecasts: Sequence[MinerForecast],
    ground_truth_grid_t1: list[list[float]],
    t1_utc: str,
    prior_ema_scores: dict[int, float],
    cloud_cover_pct: float | None = None,
    commit_block: int | None = None,
    settle_block: int | None = None,
) -> tuple[RoundSettlement, dict[int, float]]:
    """Evaluate all miner forecasts against real NASA VIIRS T1 ground truth and update EMA weights."""
    eff_cloud = challenge.weather.cloud_cover_pct if cloud_cover_pct is None else cloud_cover_pct
    g0 = np.asarray(challenge.fire_grid_t0, dtype=np.float64)
    g1 = np.asarray(ground_truth_grid_t1, dtype=np.float64)
    roi_mask = compute_roi_mask(challenge.fire_grid_t0)
    roi_count = int(np.sum(roi_mask))

    t0_cells = int(np.sum(g0 > 0.0))
    t1_cells = int(np.sum(g1 > 0.0))
    newly_ignited = int(np.sum((g0 == 0.0) & (g1 > 0.0)))

    # Normalize prior weights to build pre-settlement consensus grid
    prior_sum = sum(max(0.0, prior_ema_scores.get(f.uid, 0.0)) for f in forecasts)
    prior_norm = {
        f.uid: (max(0.0, prior_ema_scores.get(f.uid, 0.0)) / prior_sum if prior_sum > 0 else 1.0 / max(1, len(forecasts)))
        for f in forecasts
    }
    consensus_grid = build_consensus_grid(forecasts, prior_norm)

    changed_cells = int(np.sum(np.abs(g1[roi_mask] - g0[roi_mask]) > 0.0)) if roi_count > 0 else 0

    # Cloud-Aware Voiding, empty ROI, or zero-delta static thermal anomaly guard
    if eff_cloud > CLOUD_VOID_THRESHOLD_PCT or roi_count == 0 or changed_cells == 0:
        if eff_cloud > CLOUD_VOID_THRESHOLD_PCT:
            reason = f"Cloud cover {eff_cloud:.1f}% > {CLOUD_VOID_THRESHOLD_PCT:.0f}% threshold"
        elif roi_count == 0:
            reason = "Empty ROI"
        else:
            reason = "Zero spread/burnout delta (static thermal anomaly)"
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
            void_reason=reason,
            cloud_cover_pct=eff_cloud,
            roi_cell_count=roi_count,
            t0_fire_cells=t0_cells,
            t1_fire_cells=t1_cells,
            newly_ignited_cells=newly_ignited,
            static_baseline_brier=0.0,
            static_baseline_logloss=0.0,
            consensus_brier=0.0,
            consensus_skill_vs_static=0.0,
            fire_grid_t0=challenge.fire_grid_t0,
            consensus_prob_grid=consensus_grid,
            ground_truth_grid_t1=ground_truth_grid_t1,
            weather=challenge.weather.to_dict(),
            miner_scores=[],
            commit_block=commit_block,
            settle_block=settle_block,
            location_name=challenge.location_name or challenge.region,
        )
        return settlement, dict(prior_ema_scores)

    y_roi = g1[roi_mask]

    # Reference Static Persistence Baseline (hard 0.95 where currently burning, 0.02 elsewhere)
    # Any lazy miner predicting raw static (1.0/0.0) or uncalibrated persistence gets <= 0 skill!
    static_ref = np.where(g0[roi_mask] > 0.0, 0.95, 0.02)
    static_brier, static_logloss, static_proper = brier_and_logloss(static_ref, y_roi)

    # Consensus evaluation
    cons_roi = np.asarray(consensus_grid, dtype=np.float64)[roi_mask]
    cons_brier, _, cons_proper = brier_and_logloss(cons_roi, y_roi)
    cons_skill = 1.0 - (cons_brier / max(static_brier, 1e-9))

    # Extract ROI forecast vectors for all miners
    roi_vecs = [np.clip(np.asarray(f.prob_grid, dtype=np.float64)[roi_mask], 0.0, 1.0) for f in forecasts]
    latencies = [float(f.latency_ms) for f in forecasts]
    anti_copy = compute_anti_copy_multipliers(roi_vecs, latencies)

    raw_round_scores: list[tuple[MinerForecast, float, float, float, float, float, float, bool, bool, float]] = []
    updated_ema = dict(prior_ema_scores)

    for f, v_roi, (ac_mult, sybil_flag, copycat_flag) in zip(forecasts, roi_vecs, anti_copy):
        brier, logloss, proper_loss = brier_and_logloss(v_roi, y_roi)
        skill = 1.0 - (proper_loss / max(static_proper, 1e-9))
        # Also require beating raw static Brier to prevent LogLoss-only gaming
        brier_skill = 1.0 - (brier / max(static_brier, 1e-9))
        effective_skill = min(skill, brier_skill)

        if effective_skill < MIN_SKILL_GATE:
            gated_skill = 0.0
        else:
            # Convex reward curve rewards higher calibration accuracy super-linearly
            gated_skill = effective_skill ** 1.5

        t_mult = timeliness_multiplier(f.latency_ms)
        round_score = gated_skill * t_mult * ac_mult

        prev_ema = float(updated_ema.get(f.uid, round_score))
        new_ema = EMA_ALPHA * round_score + (1.0 - EMA_ALPHA) * prev_ema
        # Hard decay to 0 for persistent zero-scorers
        if round_score == 0.0 and new_ema < 1e-4:
            new_ema = 0.0
        updated_ema[f.uid] = new_ema

        raw_round_scores.append(
            (f, brier, logloss, proper_loss, brier_skill, t_mult, ac_mult, sybil_flag, copycat_flag, round_score)
        )

    ema_total = sum(max(0.0, updated_ema.get(f.uid, 0.0)) for f in forecasts)
    details: list[MinerScoreDetail] = []
    for f, brier, logloss, proper_loss, brier_skill, t_mult, ac_mult, sybil_flag, copycat_flag, round_score in raw_round_scores:
        ema_val = max(0.0, updated_ema.get(f.uid, 0.0))
        norm_w = (ema_val / ema_total) if ema_total > 1e-12 else 0.0
        details.append(
            MinerScoreDetail(
                uid=f.uid,
                hotkey=f.hotkey,
                miner_name=f.miner_name,
                model_family=f.model_family,
                brier_score=brier,
                log_loss=logloss,
                proper_loss=proper_loss,
                skill_vs_static=brier_skill,
                timeliness_mult=t_mult,
                anti_copy_mult=ac_mult,
                sybil_flag=sybil_flag,
                copycat_flag=copycat_flag,
                final_round_score=round_score,
                ema_score=ema_val,
                normalized_weight=norm_w,
                latency_ms=f.latency_ms,
                commitment_hash=f.commitment_hash,
            )
        )

    details.sort(key=lambda d: d.normalized_weight, reverse=True)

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
        roi_cell_count=roi_count,
        t0_fire_cells=t0_cells,
        t1_fire_cells=t1_cells,
        newly_ignited_cells=newly_ignited,
        static_baseline_brier=static_brier,
        static_baseline_logloss=static_logloss,
        consensus_brier=cons_brier,
        consensus_skill_vs_static=cons_skill,
        fire_grid_t0=challenge.fire_grid_t0,
        consensus_prob_grid=consensus_grid,
        ground_truth_grid_t1=ground_truth_grid_t1,
        weather=challenge.weather.to_dict(),
        miner_scores=details,
        commit_block=commit_block,
        settle_block=settle_block,
        location_name=challenge.location_name or challenge.region,
    )
    return settlement, updated_ema
