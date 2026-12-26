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
                0.55,   # is_burning_t0
                -0.52,  # min_dist_km
                1.05,   # inv_dist
                0.10,   # nbr_1_5km
                0.02,   # nbr_3km
                0.85,   # downwind_score
                0.12,   # crosswind_score
                0.45,   # upslope_score
                0.15,   # wind_speed_kmh
                0.25,   # dryness_index
                0.20,   # log_local_frp
                -0.12,  # horizon_hours
            ],
            dtype=np.float64,
        )
        self._prior_intercept = -3.05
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
        prior_logits = np.clip(X_base @ self._prior_coef + self._prior_intercept, -12.0, 12.0)
        prior_probs = 1.0 / (1.0 + np.exp(-prior_logits))

        if self._model is not None:
            ml_probs = self._model.predict_proba(X_rich)[:, 1]
            # Empirical-Bayes shrinkage: smoothly ramp HistGBM authority as verified NASA passes grow
            ml_weight = min(0.75, self._fitted_rounds / 16.0)
            probs = (1.0 - ml_weight) * prior_probs + ml_weight * ml_probs
        else:
            probs = prior_probs

        # Suppress far-field noise (>7.5 km from any active pixel) smoothly and mask ocean water
        far_mask = X_base[:, 1] > 7.5
        probs = np.where(far_mask, np.minimum(probs, 0.002), probs)
        probs = apply_land_mask(np.clip(probs, 0.001, 0.95).reshape((n, n)), challenge)
        return [[round(float(probs[y, x]), 4) for x in range(n)] for y in range(n)]
