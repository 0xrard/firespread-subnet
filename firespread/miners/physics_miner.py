"""Miner 2: Rothermel-inspired Anisotropic Wind & Upslope Spread Physics Model."""

from __future__ import annotations

import math

import numpy as np

from firespread.data.grid import apply_land_mask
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
        g0 = np.asarray(challenge.fire_grid_t0, dtype=np.float64)
        ys, xs = np.where(g0 > 0.0)
        if len(ys) == 0:
            return [[0.002] * n for _ in range(n)]

        if challenge.elevation_grid and len(challenge.elevation_grid) == n:
            elev = np.asarray(challenge.elevation_grid, dtype=np.float64)
        else:
            elev = np.full((n, n), 100.0, dtype=np.float64)

        yy, xx = np.mgrid[0:n, 0:n]
        wx = challenge.weather
        dry = float(np.clip((wx.temp_c - 10.0) / 35.0, 0.0, 1.0)) * (
            1.0 - float(np.clip(wx.rh_pct / 100.0, 0.0, 1.0))
        )
        wspd = max(0.0, float(wx.wind_speed_kmh))
        w_mag = math.hypot(wx.ux, wx.uy)
        dx_w = (wx.ux / w_mag) if w_mag > 1e-6 else 0.0
        dy_w = (wx.uy / w_mag) if w_mag > 1e-6 else 0.0

        # Rothermel-inspired anisotropic plume: aerodynamic wind-pressure drift + backing-fire suppression
        drift = min(0.75, 0.0012 * (wspd ** 1.8) * (0.5 + 0.7 * dry))
        sig_dw = 1.55 + 0.40 * min(1.5, wspd / 20.0)
        sig_uw = max(0.85, 1.38 - 0.018 * wspd)
        sig_perp = max(1.12, 1.48 - 0.011 * wspd)

        heat = np.zeros((n, n), dtype=np.float64)
        for fy, fx in zip(ys, xs):
            ry = (yy - fy) - drift * dy_w
            rx = (xx - fx) - drift * dx_w
            par = rx * dx_w + ry * dy_w
            perp = -rx * dy_w + ry * dx_w
            sig_par = np.where(par >= 0.0, sig_dw, sig_uw)
            slope_boost = 1.0 + 0.25 * np.clip((elev - elev[fy, fx]) / 120.0, -0.3, 0.8)
            heat += slope_boost * np.exp(-0.5 * ((par / sig_par) ** 2 + (perp / sig_perp) ** 2))

        env_gain = 0.095 + 0.075 * dry + 0.012 * min(2.0, wspd / 15.0)
        probs = 0.004 + 0.88 * (1.0 - np.exp(-env_gain * heat))
        probs = np.where(
            g0 > 0.0,
            np.clip(0.20 + 0.12 * np.log1p(heat) + 0.08 * dry, 0.16, 0.74),
            probs,
        )
        probs = apply_land_mask(np.clip(probs, 0.002, 0.90), challenge)
        return [[round(float(probs[y, x]), 4) for x in range(n)] for y in range(n)]
