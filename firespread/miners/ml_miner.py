"""Miner 1: Calibrated Spatiotemporal ML Miner (HistGBM + Diurnal Cycle + Wind/Slope + Fuel Moisture).

Supports strictly walk-forward out-of-sample fitting on past verified NASA satellite passes
using regularized shallow gradient-boosted trees blended with a calibrated physical prior
via Empirical-Bayes shrinkage.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from firespread.data.grid import (
    apply_land_mask,
    compute_roi_mask,
    extract_enriched_features,
)
from firespread.miners.base import BaseFireMiner
from firespread.protocol import FireChallenge


class CalibratedSpatioMLMiner(BaseFireMiner):
    def __init__(self, uid: int, hotkey: str, miner_name: str = "EmberML-WindSlope") -> None:
        super().__init__(
            uid=uid,
            hotkey=hotkey,
            miner_name=miner_name,
            model_family="Calibrated HistGBM (Diurnal + Wind + 90m DEM + Fuel Moisture)",
        )
        self._model: HistGradientBoostingClassifier | None = None
        # Empirically calibrated prior weights on the 12 core physical features (cold-start & shrinkage anchor)
        self._prior_coef = np.array(
            [
                0.65,   # is_burning_t0
                -0.92,  # min_dist_km
                0.30,   # inv_dist
                0.08,   # nbr_1_5km
                0.07,   # nbr_3km
                1.45,   # downwind_score (strong downwind boost + upwind suppression)
                0.04,   # crosswind_score
                0.55,   # upslope_score
                0.03,   # wind_speed_kmh
                0.45,   # dryness_index
                0.08,   # log_local_frp
                -0.06,  # horizon_hours
            ],
            dtype=np.float64,
        )
        self._prior_intercept = -2.85
        self._fitted_rounds = 0

    def fit_from_history(self, challenges: list[FireChallenge], ground_truths: list[list[list[float]]]) -> bool:
        """Fit a regularized shallow HistGradientBoosting classifier on historical satellite pairs."""
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for ch, gt in zip(challenges, ground_truths):
            feats = extract_enriched_features(ch)
            roi = compute_roi_mask(ch.fire_grid_t0).reshape(-1)
            y = np.asarray(gt, dtype=np.float64).reshape(-1)
            if int(np.sum(roi)) > 0:
                xs.append(feats[roi])
                ys.append((y[roi] > 0.0).astype(int))
        if not xs:
            return False
        X_all = np.vstack(xs)
        y_all = np.concatenate(ys)
        if len(np.unique(y_all)) < 2 or len(y_all) < 50:
            return False

        gbm = HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=60,
            learning_rate=0.06,
            min_samples_leaf=35,
            l2_regularization=3.0,
            random_state=42,
        )
        gbm.fit(X_all, y_all)
        self._model = gbm
        self._fitted_rounds = len(xs)
        return True

    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        n = challenge.grid_size
        X_rich = extract_enriched_features(challenge)
        X_base = X_rich[:, :12]
        is_now = X_base[:, 0]
        dist = X_base[:, 1]
        nbr1 = X_base[:, 3]
        nbr3 = X_base[:, 4]
        downwind = X_base[:, 5]
        upslope = X_base[:, 7]
        dry = X_base[:, 9]
        frp = X_base[:, 10]

        # Smooth radial persistence anchor in log-odds space + physical wind/slope/dryness/cluster-mass modulation
        base_p = np.where(
            is_now > 0.0,
            0.34,
            np.where(
                dist <= 1.5,
                0.14,
                np.where(dist <= 3.0, 0.036, np.where(dist <= 5.0, 0.011, 0.003)),
            ),
        )
        base_logit = np.log(base_p / (1.0 - base_p))
        # Centered modulations (positive for large hot dry downwind fronts, negative for cool upwind flanks)
        adj = (
            1.20 * downwind
            + 0.35 * upslope
            + 0.045 * (np.minimum(nbr3, 25.0) - 9.0)
            + 0.30 * (dry - 0.50)
            + 0.08 * (frp - 0.50)
        )
        prior_logits = np.clip(base_logit + adj, -8.0, 1.8)
        prior_probs = 1.0 / (1.0 + np.exp(-prior_logits))

        if self._model is not None:
            ml_probs = self._model.predict_proba(X_rich)[:, 1]
            # Empirical-Bayes shrinkage: smoothly ramp HistGBM authority as verified NASA passes grow
            ml_weight = min(0.65, self._fitted_rounds / 14.0)
            probs = (1.0 - ml_weight) * prior_probs + ml_weight * ml_probs
        else:
            probs = prior_probs

        # Suppress far-field noise (>7.5 km from any active pixel) smoothly and mask ocean water
        far_mask = dist > 7.5
        probs = np.where(far_mask, np.minimum(probs, 0.002), probs)
        probs = apply_land_mask(np.clip(probs, 0.002, 0.90).reshape((n, n)), challenge)
        return [[round(float(probs[y, x]), 4) for x in range(n)] for y in range(n)]
