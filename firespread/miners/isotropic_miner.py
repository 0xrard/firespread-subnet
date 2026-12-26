"""Miner 3: Multi-Source Isotropic Gaussian Thermal Diffusion (no wind, slope, or weather)."""

from __future__ import annotations

import numpy as np

from firespread.data.grid import apply_land_mask
from firespread.miners.base import BaseFireMiner
from firespread.protocol import FireChallenge


class IsotropicDiffusionMiner(BaseFireMiner):
    def __init__(self, uid: int, hotkey: str, miner_name: str = "IsotropicKernel-Base") -> None:
        super().__init__(
            uid=uid,
            hotkey=hotkey,
            miner_name=miner_name,
            model_family="Isotropic Multi-Source Gaussian Diffusion (No Wind/DEM)",
        )

    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        n = challenge.grid_size
        g0 = np.asarray(challenge.fire_grid_t0, dtype=np.float64)
        ys, xs = np.where(g0 > 0.0)
        if len(ys) == 0:
            return [[0.002] * n for _ in range(n)]

        yy, xx = np.mgrid[0:n, 0:n]
        # Pure isotropic superposition of Gaussian thermal kernels around all T0 burning pixels
        sigma = 1.55
        inv_2sig2 = 1.0 / (2.0 * sigma * sigma)
        heat = np.zeros((n, n), dtype=np.float64)
        for fy, fx in zip(ys, xs):
            heat += np.exp(-((yy - fy) ** 2 + (xx - fx) ** 2) * inv_2sig2)

        probs = 0.004 + 0.88 * (1.0 - np.exp(-0.135 * heat))
        probs = np.where(g0 > 0.0, np.clip(0.22 + 0.14 * np.log1p(heat), 0.18, 0.72), probs)
        probs = apply_land_mask(np.clip(probs, 0.002, 0.88), challenge)
        return [[round(float(probs[y, x]), 4) for x in range(n)] for y in range(n)]
