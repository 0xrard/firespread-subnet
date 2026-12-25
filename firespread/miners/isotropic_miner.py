"""Miner 3: Calibrated Isotropic Diffusion Baseline (distance-only, ignores wind & slope)."""

from __future__ import annotations

import numpy as np

from firespread.data.grid import apply_land_mask, extract_cell_features
from firespread.miners.base import BaseFireMiner
from firespread.protocol import FireChallenge


class IsotropicDiffusionMiner(BaseFireMiner):
    def __init__(self, uid: int, hotkey: str, miner_name: str = "IsotropicKernel-Base") -> None:
        super().__init__(
            uid=uid,
            hotkey=hotkey,
            miner_name=miner_name,
            model_family="Isotropic Radial Diffusion (No Wind/DEM)",
        )

    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        n = challenge.grid_size
        X = extract_cell_features(challenge)
        is_now = X[:, 0]
        dist = X[:, 1]

        # Symmetric radial kernel around T0 hotspots (no meteorological intelligence)
        probs = np.where(
            is_now > 0.0,
            0.22,
            np.where(
                dist <= 1.5,
                0.085,
                np.where(dist <= 3.0, 0.032, np.where(dist <= 5.0, 0.009, 0.002)),
            ),
        )
        probs = apply_land_mask(probs.reshape((n, n)), challenge)
        return [[round(float(probs[y, x]), 4) for x in range(n)] for y in range(n)]
