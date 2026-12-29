"""Miner 2: Rothermel-inspired Anisotropic Wind, Upslope & Sentinel-2 Fuel Physics Model."""

from __future__ import annotations

import math
from datetime import datetime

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
            model_family="Rothermel-Inspired Wind, Terrain & Sentinel-2 Fuel Advection",
        )

    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        n = challenge.grid_size
        g0 = np.asarray(challenge.fire_grid_t0, dtype=np.float64)
        has_frp = bool(challenge.frp_grid_t0 and len(challenge.frp_grid_t0) == n)
        if has_frp:
            frp0 = np.asarray(challenge.frp_grid_t0, dtype=np.float64)
            has_frp = float(np.max(frp0)) > 0.0
        else:
            frp0 = g0 * 50.0
        ys, xs = np.where(g0 > 0.0)
        if len(ys) == 0:
            return [[0.002] * n for _ in range(n)]

        if challenge.elevation_grid and len(challenge.elevation_grid) == n:
            elev = np.asarray(challenge.elevation_grid, dtype=np.float64)
        else:
            elev = np.full((n, n), 100.0, dtype=np.float64)

        raw_fuel = getattr(challenge, "fuel_grid", None)
        has_fuel = bool(raw_fuel is not None and len(raw_fuel) == n)
        if has_fuel:
            fuel = np.clip(np.asarray(raw_fuel, dtype=np.float64), 0.0, 1.0)
        else:
            fuel = np.full((n, n), 0.85, dtype=np.float64)

        yy, xx = np.mgrid[0:n, 0:n]
        wx = challenge.weather
        base_dry = float(np.clip((wx.temp_c - 10.0) / 35.0, 0.0, 1.0)) * (
            1.0 - float(np.clip(wx.rh_pct / 100.0, 0.0, 1.0))
        )
        # Blend observed Open-Meteo Vapour Pressure Deficit (kPa) when present
        obs_vpd = getattr(wx, "vpd_kpa", None)
        if obs_vpd is not None and math.isfinite(float(obs_vpd)):
            vpd_dry = float(np.clip(float(obs_vpd) / 3.5, 0.0, 1.0))
            dry = 0.55 * vpd_dry + 0.45 * base_dry
        else:
            dry = base_dry

        # Active precipitation + 72h antecedent rain + shallow 0-7cm soil moisture damping
        rain_damp = math.exp(
            -0.20 * max(0.0, float(wx.precip_mm))
            - 0.035 * max(0.0, float(wx.antecedent_rain_72h_mm))
        )
        obs_soil = getattr(wx, "soil_moisture", None)
        if obs_soil is not None and math.isfinite(float(obs_soil)):
            soil_factor = float(np.clip(1.12 - 0.65 * float(obs_soil), 0.60, 1.08))
            rain_damp *= soil_factor

        # T1-aligned diurnal flare (+) vs overnight cooling/fire-decay (-)
        try:
            t0 = datetime.fromisoformat(challenge.t0_utc.replace("Z", "+00:00"))
            t1_sol = (t0.hour + t0.minute / 60.0 + float(challenge.horizon_hours) + challenge.center_lon / 15.0) % 24.0
            diur_t1 = math.cos(math.radians((t1_sol - 14.5) * 15.0))
        except Exception:
            diur_t1 = 0.0
        diur_mod = 1.0 + 0.06 * diur_t1

        eff_dry = float(np.clip(dry * rain_damp * diur_mod, 0.0, 1.2))
        rain_cap = min(1.0, rain_damp)

        # Horizon scaling relative to nominal 12h overpass gap (advection grows faster than isotropic diffusion)
        h_ratio = float(np.clip(float(challenge.horizon_hours) / 12.0, 0.45, 1.5))
        h_adv = h_ratio ** 0.50
        h_diff = h_ratio ** 0.22

        wspd = max(0.0, float(wx.wind_speed_kmh))
        w_mag = math.hypot(wx.ux, wx.uy)
        # Keep a valid unit basis when wind is calm (w_mag==0) so (par, perp) never collapses to (0, 0)
        dx_w = (wx.ux / w_mag) if w_mag > 1e-6 else 1.0
        dy_w = (wx.uy / w_mag) if w_mag > 1e-6 else 0.0

        # Rothermel-inspired anisotropic plume: aerodynamic wind-pressure drift + backing-fire suppression
        drift = min(0.85, 0.00125 * (wspd ** 1.8) * (0.5 + 0.7 * eff_dry) * h_adv)
        sig_dw = (1.56 + 0.42 * min(1.5, wspd / 20.0)) * h_diff
        sig_uw = max(0.85, (1.36 - 0.019 * wspd) * h_diff)
        sig_perp = max(1.10, (1.46 - 0.012 * wspd) * h_diff)
        if w_mag <= 1e-6:
            sig_dw = sig_uw = sig_perp = 1.46 * h_diff

        log_ref_frp = math.log1p(50.0)
        heat = np.zeros((n, n), dtype=np.float64)
        for fy, fx in zip(ys, xs):
            ry = (yy - fy) - drift * dy_w
            rx = (xx - fx) - drift * dx_w
            par = rx * dx_w + ry * dy_w
            perp = -rx * dy_w + ry * dx_w
            sig_par = np.where(par >= 0.0, sig_dw, sig_uw)
            slope_boost = 1.0 + 0.25 * np.clip((elev - elev[fy, fx]) / 120.0, -0.3, 0.8)
            if has_frp:
                local_frp = max(0.0, float(frp0[fy, fx]))
                frp_boost = float(np.clip(1.0 + 0.055 * (math.log1p(local_frp) - log_ref_frp), 0.82, 1.25))
            else:
                frp_boost = 1.0
            heat += slope_boost * frp_boost * np.exp(-0.5 * ((par / sig_par) ** 2 + (perp / sig_perp) ** 2))

        # Target-cell Sentinel-2 fuel receptivity: blocks water/ice, strongly damps urban/bare firebreaks,
        # stays neutral (1.0) across burnable wildland fuels (rangeland/grass 0.85 & forest 0.95).
        if has_fuel:
            fuel_recept = np.where(
                fuel <= 0.02,
                0.0,
                np.where(fuel <= 0.25, 0.25, np.clip(0.25 + 1.50 * (fuel - 0.25), 0.25, 1.0)),
            )
            t0_fuel = np.clip(0.60 + 0.53 * fuel, 0.60, 1.0)
            spot_fuel = np.where(fuel <= 0.02, 0.0, np.clip(fuel / 0.75, 0.25, 1.0))
        else:
            fuel_recept = 1.0
            t0_fuel = 1.0
            spot_fuel = 1.0

        env_gain = (0.095 + 0.075 * eff_dry + 0.012 * min(2.0, wspd / 15.0)) * (0.70 + 0.30 * rain_cap) * diur_mod
        # Calibrated outer-ROI ember-spotting floor (0.007) prevents LogLoss blow-up on distant spotting
        spotting_floor = 0.007 * (0.55 + 0.45 * rain_cap) * spot_fuel
        probs = spotting_floor + (0.88 - spotting_floor) * (1.0 - np.exp(-env_gain * fuel_recept * heat))
        probs = np.where(
            g0 > 0.0,
            np.clip(
                (0.20 + 0.12 * np.log1p(heat) + 0.08 * eff_dry) * (0.65 + 0.35 * rain_cap) * diur_mod * t0_fuel,
                0.14,
                0.74,
            ),
            probs,
        )
        if has_fuel:
            probs = np.where((fuel <= 0.02) & (g0 <= 0.0), 0.0, probs)
        probs = apply_land_mask(np.clip(probs, 0.0, 0.90), challenge)
        return [[round(float(probs[y, x]), 4) for x in range(n)] for y in range(n)]

