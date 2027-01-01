"""Miner 2: Rothermel-FFDI Anisotropic Wind, Upslope & Sentinel-2 Fuel Physics Model.

Models 6-12h wildfire spread via:
  - Compact radiative core (`sig_base=1.06 km`) with dryness-responsive optical-depth shielding
    (`h_cap * tanh(heat^0.85 / h_cap)`) so cool/humid multi-cell fronts saturate realistically
    without dampening hot-dry front contrast, paired with an exponential ember-spotting tail
  - Saturated calm-to-active wind activation (`min(1, U/18)`) so calm fires decay realistically
    while severe gales never blow up ignition rates
  - Wind-power FFDI advection (`(U/20)^3 * eff_dry^1.2`): stays calm on humid winds and
    moderate hot-dry breezes (~14 km/h), activates aerodynamic head-fire drift & flank narrowing
    under true bushfire winds (>= 20 km/h) with protected backing/flanking floors
    (`sig_uw >= 0.74`, `sig_perp >= 0.81`), and zeroes drift when `w_mag <= 1e-6`
  - Anisotropic ellipse radiative-flux conservation (`(ref_area / ellipse_area)^0.80`) so
    downwind plume elongation concentrates energy forward rather than inflating total area
  - Open-Meteo VPD, 0-7cm soil moisture, active + 72h rain damping, T1 diurnal cycle,
    per-pixel FRP intensity, Copernicus DEM upslope boost, and Sentinel-2 10m fuel barriers
"""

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
            model_family="Rothermel-FFDI Anisotropic Plume, Terrain & Sentinel-2 Fuel Advection",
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
        diur_mod = 1.0 + 0.11 * diur_t1

        eff_dry = float(np.clip(dry * rain_damp * diur_mod, 0.0, 1.2))
        rain_cap = min(1.0, rain_damp)

        # Horizon scaling relative to nominal 12h overpass gap (advection grows faster than diffusion)
        h_ratio = float(np.clip(float(challenge.horizon_hours) / 12.0, 0.45, 1.5))
        h_adv = h_ratio ** 0.48
        h_diff = h_ratio ** 0.30

        wspd = max(0.0, float(wx.wind_speed_kmh))
        w_act = min(1.0, wspd / 18.0)
        w_mag = math.hypot(wx.ux, wx.uy)

        sig_base = 1.06
        if w_mag <= 1e-6:
            # Keep a valid isotropic unit basis with zero advection drift when mean wind vector vanishes
            dx_w = 1.0
            dy_w = 0.0
            drift = 0.0
            sig_dw = sig_uw = sig_perp = (sig_base - 0.02) * h_diff
        else:
            dx_w = wx.ux / w_mag
            dy_w = wx.uy / w_mag
            # Wind-power FFDI advection ((U/20)^3 * eff_dry^1.2):
            # stays inactive on humid winds and moderate hot-dry breezes (~14 km/h, preventing
            # upwind hollowing) while activating crisp head-fire drift & flank narrowing during
            # true bushfire winds (>= 20 km/h) with protected backing/flanking floors.
            q_ffdi = ((wspd / 20.0) ** 3.0) * (max(eff_dry, 0.0) ** 1.2)
            q_gale = max(0.0, q_ffdi - 0.32)
            drift = min(0.48, (0.26 * q_ffdi + 1.60 * q_gale) * h_adv)
            sig_dw = (
                sig_base
                + 0.32 * min(1.8, wspd / 20.0) * (0.60 + 0.65 * eff_dry)
                + 0.14 * min(1.5, q_gale)
            ) * h_diff
            sig_uw = max(0.74, (sig_base - 0.04 - 0.22 * q_ffdi - 1.40 * q_gale) * h_diff)
            sig_perp = max(0.81, (sig_base - 0.02 - 0.14 * q_ffdi - 0.90 * q_gale) * h_diff)

        # Radiative flux conservation across anisotropic ellipse stretching
        ellipse_area = max(0.35, 0.5 * (sig_dw + sig_uw) * sig_perp)
        ref_area = (sig_base * h_diff) ** 2
        area_norm = float(np.clip((ref_area / ellipse_area) ** 0.80, 0.68, 1.12))

        log_ref_frp = math.log1p(50.0)
        heat = np.zeros((n, n), dtype=np.float64)
        spot_heat = np.zeros((n, n), dtype=np.float64)
        for fy, fx in zip(ys, xs):
            ry = (yy - fy) - drift * dy_w
            rx = (xx - fx) - drift * dx_w
            par = rx * dx_w + ry * dy_w
            perp = -rx * dy_w + ry * dx_w
            sig_par = np.where(par >= 0.0, sig_dw, sig_uw)
            slope_boost = 1.0 + 0.32 * np.clip((elev - elev[fy, fx]) / 100.0, -0.28, 0.90)
            if has_frp:
                local_frp = max(0.0, float(frp0[fy, fx]))
                frp_boost = float(np.clip(1.0 + 0.08 * (math.log1p(local_frp) - log_ref_frp), 0.78, 1.32))
            else:
                frp_boost = 1.0
            d_aniso = np.sqrt((par / sig_par) ** 2 + (perp / sig_perp) ** 2)
            heat += slope_boost * frp_boost * np.exp(-0.5 * (d_aniso ** 2))
            spot_heat += slope_boost * frp_boost * np.exp(-1.08 * d_aniso)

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

        # Dryness-responsive optical-depth radiative shielding: preserves heat^0.85 flux on
        # isolated & active hot-dry fronts while saturating multi-cell overlap in cool/humid
        # fires so large damp fires never blow up perimeter ignition probabilities.
        hp = np.power(np.maximum(heat, 0.0), 0.85)
        h_cap = 1.5 + 4.0 * eff_dry
        eff_heat = h_cap * np.tanh(hp / h_cap)
        eff_spot = np.power(np.maximum(spot_heat, 0.0), 0.68)

        env_gain = (0.092 + 0.140 * eff_dry + 0.075 * w_act) * area_norm * (0.62 + 0.38 * rain_cap) * diur_mod
        spot_gain = (0.011 + 0.014 * eff_dry + 0.008 * w_act) * area_norm * (0.60 + 0.40 * rain_cap) * diur_mod
        spotting_floor = 0.0070 * (0.55 + 0.45 * rain_cap) * spot_fuel
        total_rate = fuel_recept * (env_gain * eff_heat + spot_gain * eff_spot)
        probs = spotting_floor + (0.88 - spotting_floor) * (1.0 - np.exp(-total_rate))

        h_decay = max(0.88, 1.0 - 0.04 * (h_ratio - 1.0))
        t0_p = (
            (0.100 + 0.080 * np.log1p(heat) + 0.092 * eff_dry + 0.095 * w_act)
            * (0.62 + 0.38 * rain_cap)
            * (1.0 + 0.09 * diur_t1)
            * h_decay
            * t0_fuel
        )
        probs = np.where(g0 > 0.0, np.clip(t0_p, 0.12, 0.74), probs)
        if has_fuel:
            probs = np.where((fuel <= 0.02) & (g0 <= 0.0), 0.0, probs)
        probs = apply_land_mask(np.clip(probs, 0.0, 0.90), challenge)
        return [[round(float(probs[y, x]), 4) for x in range(n)] for y in range(n)]

