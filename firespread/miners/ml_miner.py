"""Miner 1: Calibrated Spatiotemporal ML Miner (Base-Margin Residual Logit + HistGBR + Fire-Decay + Fuel).

Supports strictly walk-forward out-of-sample fitting on past verified NASA satellite passes
using equal-round weighted burnable-land training:
  Stage 0 (Analytical Base Margin): calibrated radial decay, discrete topological perimeter
          concavity (log-neighbor contact at 1.5km & 3km), isolated-ember burnout, saturated
          calm-to-active wind energy, zero-referenced downwind advection, upslope, VPD / 0-7cm
          soil moisture, T1-aligned diurnal solar flare/cooling, real FRP intensity, and
          Sentinel-2 10m Land Cover fuel load.
  Stage 1 (Scale-Safe Offset Logistic Residual): exact convex Newton-Raphson IRLS with true
          round-unit weights, hierarchical Empirical-Bayes L2 shrinkage (`reg_base=6`,
          `reg_cov=20`), and physical-scale standardization floors (`sd >= 0.35`, `|z| <= 3`)
          that eliminate small-N OOD logit explosions when weather/fuel regimes shift.
  Stage 2 (Spatial Residual HistGBR): shallow regularized `HistGradientBoostingRegressor`
          restricted to spatially modulated features (no round-constant fire-ID memorization),
          fit on weighted Newton pseudo-residuals and blended via `0.10 * n / (n + 24)`.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from firespread.data.grid import (
    apply_land_mask,
    compute_land_mask,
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
            model_family="Base-Margin Residual Logit + HistGBR (Topological Concavity, Diurnal Decay, VPD & Fuel)",
        )
        self._res_w: np.ndarray | None = None
        self._res_mu: np.ndarray | None = None
        self._res_sd: np.ndarray | None = None
        self._model: HistGradientBoostingRegressor | None = None
        self._fitted_rounds = 0

    def reset(self) -> None:
        """Drop any fitted state so inference falls back to the physics prior (no stale/lookahead fit)."""
        self._res_w = None
        self._res_mu = None
        self._res_sd = None
        self._model = None
        self._fitted_rounds = 0

    @staticmethod
    def _fuel_adjustment(fuel: np.ndarray, g0: np.ndarray) -> np.ndarray:
        """Sentinel-2 land cover fuel modulation: blocks water/ice, suppresses bare/urban firebreaks,
        and stays neutral across burnable wildland (grassland 0.85 & forest 0.95) for ML adaptation."""
        return np.where(
            fuel <= 0.02,
            -4.5,
            np.where(
                fuel <= 0.25,
                -1.45 * (1.0 - g0) - 0.45 * g0,
                np.where(fuel < 0.75, -0.55 * (0.75 - fuel) * (1.0 - 0.5 * g0), 0.0),
            ),
        )

    @classmethod
    def _prior_logits(cls, challenge: FireChallenge, X_rich: np.ndarray) -> np.ndarray:
        """Calibrated scale-safe spatial, topological concavity, wind/slope, diurnal fire-decay, VPD & fuel prior."""
        g0 = X_rich[:, 0]
        dist = X_rich[:, 1]
        nbr1 = X_rich[:, 3]
        nbr3 = X_rich[:, 4]
        dw = X_rich[:, 5]
        cw = X_rich[:, 6]
        upslope = X_rich[:, 7]
        dry = X_rich[:, 9]
        h_norm = X_rich[:, 11]
        diur_t1 = X_rich[:, 12]
        rain_wet = X_rich[:, 18]
        vpd_n = X_rich[:, 21]
        soil_d = X_rich[:, 22]
        fuel = X_rich[:, 23]
        frp_c = X_rich[:, 24]
        ember_decay = X_rich[:, 25]
        precip = max(0.0, float(challenge.weather.precip_mm))

        # Calibrated radial log-odds curve across burning, active-front, and outer-ROI regimes
        unburned_logit = 0.14 - 1.56 * np.minimum(dist, 2.2) - 0.56 * np.maximum(0.0, dist - 2.2)
        base_logit = np.where(g0 > 0.0, -0.74, unburned_logit)

        # FFDI / Rothermel super-linear wind-dryness coupling (phi_w ~ U^1.85):
        # stays calm on mild passes, forms a sharp directional plume under hot dry gales
        wspd = max(0.0, float(challenge.weather.wind_speed_kmh))
        dry_val = float(dry[0]) if len(dry) else 0.5
        adv_idx = min(2.1, ((wspd / 25.0) ** 1.85) * (0.35 + 1.05 * dry_val))

        # Discrete topological perimeter concavity (log-neighbor contact at 1.5km & 3km):
        # concave pockets ignite hotter than exposed tips, distinct from continuous Gaussian kernels
        flank_shield = np.clip(1.0 - 0.56 * adv_idx * cw, 0.25, 1.0)
        near_concavity = np.where(
            (g0 <= 0.0) & (dist <= 1.5),
            0.34 * 1.35 * flank_shield * (np.log1p(np.minimum(nbr1, 6.0)) - math.log1p(1.6)),
            0.0,
        )
        mid_concavity = np.where(
            (g0 <= 0.0) & (dist > 1.5) & (dist <= 3.5),
            0.24 * 1.35 * (np.log1p(np.minimum(nbr3, 12.0)) - math.log1p(2.2)),
            0.0,
        )
        # Isolated burning pixel burnout (isolated embers decay faster than active contiguous fronts)
        iso_burnout = np.where(
            g0 > 0.0,
            0.14 * (np.log1p(np.minimum(nbr1, 6.0)) - math.log1p(1.8))
            - 0.45 * np.clip(ember_decay - 0.28, -0.22, 0.35),
            0.0,
        )

        # Directional wind advection with lateral crosswind & backing-flank narrowing
        unb_roi = (g0 <= 0.0) & (dist <= 5.0)
        dw_mean = float(np.mean(dw[unb_roi])) if np.any(unb_roi) else 0.0
        dw_eff = np.where(
            g0 <= 0.0,
            1.22 * adv_idx * (dw - 0.50 * dw_mean)
            - 0.62 * adv_idx * cw
            - 0.28 * adv_idx * np.maximum(0.0, 0.22 - dw),
            0.18 * adv_idx * np.clip(dw, -0.5, 0.5),
        )

        # Use observed Open-Meteo VPD & 0-7cm soil moisture when available; keep dryness proxy otherwise
        dry_term = (
            0.24 * (vpd_n - 0.85)
            if getattr(challenge.weather, "vpd_kpa", None) is not None
            else 0.22 * (dry - 0.50)
        )
        soil_term = (
            0.16 * (soil_d - 0.65)
            if getattr(challenge.weather, "soil_moisture", None) is not None
            else 0.0
        )
        # Saturated calm-to-active wind energy: calm fires decay faster while gales stay calibrated
        w_act = min(1.0, wspd / 18.0) - 0.65
        wind_energy = 0.38 * w_act

        # Radiative FRP persistence acts strongest on active burning cells, gently on immediate perimeter
        frp_term = np.where(g0 > 0.0, 0.68 * frp_c, 0.16 * frp_c)

        adj = (
            near_concavity
            + mid_concavity
            + iso_burnout
            + dw_eff
            + 0.52 * upslope
            + dry_term
            + soil_term
            + wind_energy
            + 0.22 * diur_t1                # T1 afternoon flare (+) vs nighttime cooling/decay (-)
            - 0.14 * precip                 # Active rainfall damping
            - 0.10 * rain_wet               # 72h antecedent fuel wetting
            + frp_term                      # High-FRP persistence vs low-FRP smoldering decay
            - 0.10 * g0 * (h_norm - 1.0)    # Longer overpass horizons reduce T0 persistence
        )
        return np.clip(base_logit + adj + cls._fuel_adjustment(fuel, g0), -6.2, 1.6)

    @staticmethod
    def _residual_design(X_rich: np.ndarray) -> np.ndarray:
        """Design matrix for scale-safe L2-regularized offset logistic calibration:
        3 unscaled regime indicators (intercept, burning, active front) + 9 physical covariates."""
        n = X_rich.shape[0]
        g0 = X_rich[:, 0]
        dist = X_rich[:, 1]
        is_front = ((g0 <= 0.0) & (dist <= 1.5)).astype(np.float64)
        log_n1 = np.log1p(np.minimum(X_rich[:, 3], 6.0))
        log_n3 = np.log1p(np.minimum(X_rich[:, 4], 12.0))
        return np.column_stack(
            [
                np.ones(n, dtype=np.float64),     # 0: regional / seasonal intercept offset
                g0,                               # 1: is_burning_t0 regime offset
                is_front,                         # 2: immediate active-front regime offset
                log_n1 * (1.0 - g0),              # 3: near-front topological concavity
                log_n3 * (1.0 - g0),              # 4: 3km neighborhood concavity
                X_rich[:, 12],                    # 5: diurnal_t1 (afternoon flare vs night decay)
                X_rich[:, 13],                    # 6: dw_wind_vpd advection interaction
                X_rich[:, 7],                     # 7: upslope_score
                X_rich[:, 21],                    # 8: vpd_norm
                X_rich[:, 23],                    # 9: Sentinel-2 fuel_load
                X_rich[:, 24],                    # 10: frp_intensity_centered
                X_rich[:, 25],                    # 11: ember_decay
            ]
        )

    @staticmethod
    def _gbm_features(X_rich: np.ndarray, base_logit: np.ndarray) -> np.ndarray:
        """Strictly spatially modulated feature matrix for functional Newton-step residual HistGBR
        (excludes round-constant weather scalars so shallow trees never memorize fire IDs)."""
        return np.column_stack(
            [
                base_logit,                       # 0: analytical base-margin log-odds
                X_rich[:, 0],                     # 1: is_burning_t0
                X_rich[:, 1],                     # 2: min_dist_km
                np.minimum(X_rich[:, 3], 6.0),    # 3: bounded nbr_1_5km
                X_rich[:, 4],                     # 4: nbr_3km
                X_rich[:, 5],                     # 5: downwind_score
                X_rich[:, 7],                     # 6: upslope_score
                X_rich[:, 13],                    # 7: dw_wind_vpd (spatially modulated advection)
                X_rich[:, 14],                    # 8: diurnal_front (spatially modulated diurnal)
                X_rich[:, 23],                    # 9: Sentinel-2 fuel_load
                X_rich[:, 24],                    # 10: frp_intensity_centered
                X_rich[:, 25],                    # 11: ember_decay
            ]
        )

    def fit_from_history(self, challenges: list[FireChallenge], ground_truths: list[list[list[float]]]) -> bool:
        """Fit equal-round weighted offset logistic residual & functional HistGBR on burnable land."""
        offsets: list[np.ndarray] = []
        res_xs: list[np.ndarray] = []
        gbm_xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        ws: list[np.ndarray] = []

        for ch, gt in zip(challenges, ground_truths):
            X_rich = extract_enriched_features(ch)
            roi = (
                compute_roi_mask(ch.fire_grid_t0)
                & compute_land_mask(elevation_grid=ch.elevation_grid, fire_grid_t0=ch.fire_grid_t0)
            ).reshape(-1)
            cnt = int(np.sum(roi))
            if cnt == 0:
                continue
            prior_l = self._prior_logits(ch, X_rich)
            offsets.append(prior_l[roi])
            res_xs.append(self._residual_design(X_rich)[roi])
            gbm_xs.append(self._gbm_features(X_rich, prior_l)[roi])
            ys.append((np.asarray(gt, dtype=np.float64).reshape(-1)[roi] > 0.0).astype(np.float64))
            # True round-unit weighting (total weight = 1.0 per verified round)
            ws.append(np.full(cnt, 1.0 / cnt, dtype=np.float64))

        if not offsets:
            return False

        off_all = np.concatenate(offsets)
        Xr_all = np.vstack(res_xs)
        Xg_all = np.vstack(gbm_xs)
        y_all = np.concatenate(ys)
        w_all = np.concatenate(ws)
        if len(np.unique(y_all)) < 2 or len(y_all) < 50:
            return False

        # Scale-safe covariate standardization: floor sd >= 0.35 and clip z in [-3, 3]
        # Prevents OOD logit explosions when early passes have near-constant diurnal/slope/fuel values
        mu = np.mean(Xr_all[:, 3:], axis=0)
        sd = np.maximum(np.std(Xr_all[:, 3:], axis=0), 0.35)
        Z_cov = np.clip((Xr_all[:, 3:] - mu) / sd, -3.0, 3.0)
        Z = np.column_stack([Xr_all[:, :3], Z_cov])

        # Stage 1: Exact convex L2-regularized Newton-Raphson IRLS with hierarchical Empirical-Bayes prior
        reg = np.array([6.0] * 3 + [20.0] * (Z.shape[1] - 3), dtype=np.float64)
        theta = np.zeros(Z.shape[1], dtype=np.float64)
        for _ in range(10):
            eta = np.clip(off_all + Z @ theta, -10.0, 10.0)
            p = 1.0 / (1.0 + np.exp(-eta))
            grad = Z.T @ (w_all * (p - y_all)) + reg * theta
            hess_w = w_all * np.maximum(p * (1.0 - p), 1e-6)
            H = (Z.T * hess_w) @ Z + np.diag(reg)
            step = np.linalg.solve(H, grad)
            theta -= step
            if float(np.max(np.abs(step))) < 1e-5:
                break

        # Stage 2: Functional Newton-step residual HistGBR on (y - p_cal) / h_cal weighted by w * h_cal
        eta_cal = np.clip(off_all + Z @ theta, -10.0, 10.0)
        p_cal = 1.0 / (1.0 + np.exp(-eta_cal))
        h_cal = np.maximum(p_cal * (1.0 - p_cal), 0.03)
        newton_target = np.clip((y_all - p_cal) / h_cal, -2.5, 2.5)
        newton_w = (w_all * 100.0) * h_cal

        gbm = HistGradientBoostingRegressor(
            max_depth=2,
            max_iter=20,
            learning_rate=0.04,
            min_samples_leaf=100,
            l2_regularization=120.0,
            random_state=42,
        )
        gbm.fit(Xg_all, newton_target, sample_weight=newton_w)

        self._res_w = theta
        self._res_mu = mu
        self._res_sd = sd
        self._model = gbm
        self._fitted_rounds = len(offsets)
        return True

    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        n = challenge.grid_size
        X_rich = extract_enriched_features(challenge)
        g0 = X_rich[:, 0]
        dist = X_rich[:, 1]
        fuel = X_rich[:, 23]
        prior_l = self._prior_logits(challenge, X_rich)

        if (
            self._res_w is not None
            and self._res_mu is not None
            and self._res_sd is not None
            and self._model is not None
        ):
            Zr_raw = self._residual_design(X_rich)
            Z_cov = np.clip((Zr_raw[:, 3:] - self._res_mu) / self._res_sd, -3.0, 3.0)
            Z = np.column_stack([Zr_raw[:, :3], Z_cov])
            delta_lr = np.clip(Z @ self._res_w, -0.55, 0.55)
            Xg = self._gbm_features(X_rich, prior_l)
            tree_shrink = 0.10 * (self._fitted_rounds / (self._fitted_rounds + 24.0))
            delta_gb = np.clip(self._model.predict(Xg) * tree_shrink, -0.30, 0.30)
            final_logit = prior_l + delta_lr + delta_gb
        else:
            final_logit = prior_l

        probs = 1.0 / (1.0 + np.exp(-np.clip(final_logit, -6.2, 1.6)))
        probs = np.where(dist > 7.5, np.minimum(probs, 0.002), probs)
        # Hard non-burnable water/ice barrier from Sentinel-2 land cover when not burning at T0
        probs = np.where((fuel <= 0.02) & (g0 <= 0.0), 0.0, probs)
        probs = apply_land_mask(np.clip(probs, 0.0, 0.90).reshape((n, n)), challenge)
        return [[round(float(probs[y, x]), 4) for x in range(n)] for y in range(n)]
