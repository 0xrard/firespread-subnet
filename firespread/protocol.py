"""Typed protocol schemas for validator-miner communication and on-chain commitments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class WeatherContext:
    temp_c: float
    rh_pct: float
    wind_speed_kmh: float
    wind_to_deg: float  # Direction wind is blowing TOWARD (0=North, 90=East, 180=South, 270=West)
    ux: float           # Eastward wind component (km/h)
    uy: float           # Northward wind component (km/h)
    cloud_cover_pct: float
    precip_mm: float = 0.0
    antecedent_rain_72h_mm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "temp_c": round(self.temp_c, 2),
            "rh_pct": round(self.rh_pct, 2),
            "wind_speed_kmh": round(self.wind_speed_kmh, 2),
            "wind_to_deg": round(self.wind_to_deg, 1),
            "ux": round(self.ux, 3),
            "uy": round(self.uy, 3),
            "cloud_cover_pct": round(self.cloud_cover_pct, 1),
            "precip_mm": round(self.precip_mm, 2),
            "antecedent_rain_72h_mm": round(self.antecedent_rain_72h_mm, 2),
        }


@dataclass
class FireChallenge:
    """Challenge sent from Validator to Miners at T0 (before next satellite overpass)."""

    round_id: str
    cluster_id: str
    region: str
    center_lat: float
    center_lon: float
    t0_utc: str
    horizon_hours: float
    grid_size: int
    cell_size_km: float
    fire_grid_t0: list[list[float]]       # 21x21 binary active fire mask at T0
    frp_grid_t0: list[list[float]]        # 21x21 max Fire Radiative Power (MW) at T0
    elevation_grid: list[list[float]]     # 21x21 terrain elevation (meters)
    weather: WeatherContext
    active_pixel_count: int = 0
    max_frp: float = 0.0
    location_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "cluster_id": self.cluster_id,
            "region": self.region,
            "location_name": self.location_name or self.region,
            "center_lat": round(self.center_lat, 5),
            "center_lon": round(self.center_lon, 5),
            "t0_utc": self.t0_utc,
            "horizon_hours": round(self.horizon_hours, 2),
            "grid_size": self.grid_size,
            "cell_size_km": self.cell_size_km,
            "fire_grid_t0": self.fire_grid_t0,
            "frp_grid_t0": self.frp_grid_t0,
            "elevation_grid": self.elevation_grid,
            "weather": self.weather.to_dict(),
            "active_pixel_count": self.active_pixel_count,
            "max_frp": round(self.max_frp, 2),
        }


@dataclass
class MinerForecast:
    """Probabilistic spread forecast returned by a Miner for a FireChallenge."""

    uid: int
    hotkey: str
    miner_name: str
    model_family: str
    round_id: str
    prob_grid: list[list[float]]          # 21x21 burn probabilities in [0, 1] at T0 + horizon
    latency_ms: float
    submitted_at_utc: str
    commitment_hash: str = ""

    def compute_commitment_hash(self) -> str:
        """Deterministic SHA-256 commitment sealing the forecast prior to satellite overpass."""
        payload = json.dumps(
            {
                "uid": self.uid,
                "hotkey": self.hotkey,
                "round_id": self.round_id,
                "prob_grid": [[round(float(v), 4) for v in row] for row in self.prob_grid],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def __post_init__(self) -> None:
        if not self.commitment_hash:
            self.commitment_hash = self.compute_commitment_hash()


@dataclass
class MinerScoreDetail:
    uid: int
    hotkey: str
    miner_name: str
    model_family: str
    brier_score: float
    log_loss: float
    proper_loss: float
    skill_vs_static: float
    timeliness_mult: float
    anti_copy_mult: float
    sybil_flag: bool
    copycat_flag: bool
    final_round_score: float
    ema_score: float
    normalized_weight: float
    latency_ms: float
    commitment_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "hotkey": self.hotkey,
            "miner_name": self.miner_name,
            "model_family": self.model_family,
            "brier_score": round(self.brier_score, 5),
            "log_loss": round(self.log_loss, 5),
            "proper_loss": round(self.proper_loss, 5),
            "skill_vs_static": round(self.skill_vs_static, 4),
            "timeliness_mult": round(self.timeliness_mult, 4),
            "anti_copy_mult": round(self.anti_copy_mult, 4),
            "sybil_flag": self.sybil_flag,
            "copycat_flag": self.copycat_flag,
            "final_round_score": round(self.final_round_score, 5),
            "ema_score": round(self.ema_score, 5),
            "normalized_weight": round(self.normalized_weight, 5),
            "latency_ms": round(self.latency_ms, 2),
            "commitment_hash": self.commitment_hash,
        }


@dataclass
class RoundSettlement:
    """Verified outcome after the next NASA VIIRS overpass arrives."""

    round_id: str
    cluster_id: str
    region: str
    center_lat: float
    center_lon: float
    t0_utc: str
    t1_utc: str
    horizon_hours: float
    voided: bool
    void_reason: str | None
    cloud_cover_pct: float
    roi_cell_count: int
    t0_fire_cells: int
    t1_fire_cells: int
    newly_ignited_cells: int
    static_baseline_brier: float
    static_baseline_logloss: float
    consensus_brier: float
    consensus_skill_vs_static: float
    fire_grid_t0: list[list[float]]
    consensus_prob_grid: list[list[float]]
    ground_truth_grid_t1: list[list[float]]
    weather: dict[str, Any]
    miner_scores: list[MinerScoreDetail] = field(default_factory=list)
    commit_block: int | None = None
    settle_block: int | None = None
    set_weights_tx: str | None = None
    location_name: str = ""
    t0_anchors: dict[str, list[float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "cluster_id": self.cluster_id,
            "region": self.region,
            "location_name": self.location_name or self.region,
            "center_lat": round(self.center_lat, 5),
            "center_lon": round(self.center_lon, 5),
            "t0_utc": self.t0_utc,
            "t1_utc": self.t1_utc,
            "horizon_hours": round(self.horizon_hours, 2),
            "voided": self.voided,
            "void_reason": self.void_reason,
            "cloud_cover_pct": round(self.cloud_cover_pct, 1),
            "roi_cell_count": self.roi_cell_count,
            "t0_fire_cells": self.t0_fire_cells,
            "t1_fire_cells": self.t1_fire_cells,
            "newly_ignited_cells": self.newly_ignited_cells,
            "static_baseline_brier": round(self.static_baseline_brier, 5),
            "static_baseline_logloss": round(self.static_baseline_logloss, 5),
            "consensus_brier": round(self.consensus_brier, 5),
            "consensus_skill_vs_static": round(self.consensus_skill_vs_static, 4),
            "fire_grid_t0": self.fire_grid_t0,
            "consensus_prob_grid": [[round(v, 4) for v in row] for row in self.consensus_prob_grid],
            "ground_truth_grid_t1": self.ground_truth_grid_t1,
            "weather": self.weather,
            "miner_scores": [m.to_dict() for m in self.miner_scores],
            "commit_block": self.commit_block,
            "settle_block": self.settle_block,
            "set_weights_tx": self.set_weights_tx,
            "t0_anchors": self.t0_anchors,
        }
