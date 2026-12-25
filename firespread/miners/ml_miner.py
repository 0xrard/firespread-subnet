"""Miner 1: Calibrated Spatiotemporal ML Miner (Logistic/Ridge + Wind + Terrain Slope).

Supports out-of-fold fitting on past verified satellite passes so predictions are strictly
calibrated to empirical wildfire spread base rates while exploiting wind & terrain alignment.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from firespread.data.grid import apply_land_mask, compute_roi_mask, extract_cell_features
from firespread.miners.base import BaseFireMiner
from firespread.protocol import FireChallenge


class CalibratedSpatioMLMiner(BaseFireMiner):
    def __init__(self, uid: int, hotkey: str, miner_name: str = "EmberML-WindSlope") -> None:
        super().__init__(
            uid=uid,
            hotkey=hotkey,
            miner_name=miner_name,
            model_family="Calibrated Logistic ML (Wind + 90m DEM + FRP)",
        )
        self._model: Pipeline | None = None
        # Empirically calibrated prior weights (used before online refit on historical passes)
        self._prior_coef = np.array(
            [
                0.75,   # is_burning_t0
                -0.48,  # min_dist_km
                1.35,   # inv_dist
                0.22,   # nbr_1_5km
                0.04,   # nbr_3km
                0.95,   # downwind_score
                0.15,   # crosswind_score
                0.55,   # upslope_score
                0.20,   # wind_speed_kmh
                0.35,   # dryness_index
                0.28,   # log_local_frp
                -0.12,  # horizon_hours
            ],
            dtype=np.float64,
        )
        self._prior_intercept = -2.95
        self._fitted_rounds = 0

    def fit_from_history(self, challenges: list[FireChallenge], ground_truths: list[list[list[float]]]) -> bool:
        """Fit a strictly calibrated logistic classifier on historical satellite pairs."""
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for ch, gt in zip(challenges, ground_truths):
            feats = extract_cell_features(ch)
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

        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=42)),
            ]
        )
        pipe.fit(X_all, y_all)
        self._model = pipe
        self._fitted_rounds = len(xs)
        return True

    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        n = challenge.grid_size
        X = extract_cell_features(challenge)
        prior_logits = np.clip(X @ self._prior_coef + self._prior_intercept, -12.0, 12.0)
        prior_probs = 1.0 / (1.0 + np.exp(-prior_logits))

        if self._model is not None:
            ml_probs = self._model.predict_proba(X)[:, 1]
            # Empirical-Bayes shrinkage: increase ML weight smoothly as verified satellite history grows
            ml_weight = min(0.65, self._fitted_rounds / 25.0)
            probs = (1.0 - ml_weight) * prior_probs + ml_weight * ml_probs
        else:
            probs = prior_probs

        # Suppress far-field noise (>7km from any active pixel) smoothly and mask ocean water
        far_mask = X[:, 1] > 7.5
        probs = np.where(far_mask, np.minimum(probs, 0.002), probs)
        probs = apply_land_mask(np.clip(probs, 0.001, 0.95).reshape((n, n)), challenge)
        return [[round(float(probs[y, x]), 4) for x in range(n)] for y in range(n)]
