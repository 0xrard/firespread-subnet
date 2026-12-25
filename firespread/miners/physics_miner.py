"""Miner 2: Rothermel-inspired Wind & Upslope Cellular Spread Physics Model."""

from __future__ import annotations

import math

import numpy as np

from firespread.data.grid import apply_land_mask, extract_cell_features
from firespread.miners.base import BaseFireMiner
from firespread.protocol import FireChallenge


class WindSlopePhysicsMiner(BaseFireMiner):
    def __init__(self, uid: int, hotkey: str, miner_name: str = "RothermelWind-CA") -> None:
        super().__init__(
            uid=uid,
            hotkey=hotkey,
            miner_name=miner_name,
            model_family="Rothermel-Inspired Wind & Terrain Advection",
        )

    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        n = challenge.grid_size
        X = extract_cell_features(challenge)
        # Features:
        # 0:is_burning_t0, 1:min_dist_km, 2:inv_dist, 3:nbr_1_5km, 4:nbr_3km,
        # 5:downwind_score, 6:crosswind_score, 7:upslope_score, 8:wind_speed/30,
        # 9:dryness_index, 10:log_frp/5, 11:horizon/12
        is_now = X[:, 0]
        dist = X[:, 1]
        nbr1 = X[:, 3]
        downwind = np.maximum(0.0, X[:, 5])
        upslope = np.maximum(0.0, X[:, 7])
        wspd = X[:, 8]
        dry = X[:, 9]
        frp = X[:, 10]
        horizon = X[:, 11]

        # Physical spread rate factor (higher in hot/dry/windy/high-FRP conditions)
        spread_factor = (1.0 + 1.2 * wspd) * (0.7 + 0.6 * dry) * (0.8 + 0.4 * frp)
        # Advection plume along wind + uphill slope
        advection = (1.8 * downwind + 1.1 * upslope) * spread_factor

        # Calibrated burn probability combining active persistence decay + spread plume
        logits = (
            -3.05
            + 1.05 * is_now
            + 0.20 * np.minimum(nbr1, 6.0)
            + 0.85 * advection
            - 0.52 * dist
            - 0.10 * horizon
        )
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))
        probs = np.where(dist > 7.5, np.minimum(probs, 0.002), probs)
        probs = apply_land_mask(np.clip(probs, 0.001, 0.92).reshape((n, n)), challenge)
        return [[round(float(probs[y, x]), 4) for x in range(n)] for y in range(n)]
