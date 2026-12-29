"""Typed protocol schemas for validator-miner communication and on-chain commitments."""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any


def format_utc_z(value: datetime | str) -> str:
    """Normalize a UTC timestamp to the single snapshot format ``...Z`` (D4).

    Idempotent: ``...Z``, ``...+00:00`` and even a legacy ``...ZZ`` all map to
    exactly one trailing ``Z`` for the same instant; naive datetimes are
    assumed UTC. Fractional seconds are preserved when present.
    """
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        while text.endswith("ZZ"):
            text = text[:-1]
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def generate_round_id(
    cluster_id: str,
    t0_dt: datetime,
    prefix: str = "",
    horizon_hours: float = 12.0,
) -> str:
    """Create a deterministic canonical round_id per (cluster_id, t0_dt, horizon_hours) (B-01).

    Idempotency across repeated cron runs is enforced by deterministic round_id; cryptographic
    per-challenge uniqueness and anti-replay binding (B-04) live in `FireChallenge.nonce` and
    per-request `request_nonce`.
    """
    ts = t0_dt.astimezone(timezone.utc).strftime("%Y%m%d%H%M")
    h_tag = f"H{int(round(float(horizon_hours)))}"
    base = f"{prefix}{cluster_id}-{ts}-{h_tag}" if prefix else f"{cluster_id}-{ts}-{h_tag}"
    return base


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
    cloud_data_status: str = "observed"  # "observed" | "stale_cache" | "unknown"
    vpd_kpa: float | None = None         # Vapour Pressure Deficit (kPa) — primary dead-fuel flammability driver
    soil_moisture: float | None = None   # Shallow 0-7cm volumetric soil moisture (m3/m3)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "temp_c": round(float(self.temp_c), 2),
            "rh_pct": round(float(self.rh_pct), 2),
            "wind_speed_kmh": round(float(self.wind_speed_kmh), 2),
            "wind_to_deg": round(float(self.wind_to_deg), 1),
            "ux": round(float(self.ux), 3),
            "uy": round(float(self.uy), 3),
            "cloud_cover_pct": round(float(self.cloud_cover_pct), 1),
            "precip_mm": round(float(self.precip_mm), 2),
            "antecedent_rain_72h_mm": round(float(self.antecedent_rain_72h_mm), 2),
            "cloud_data_status": str(self.cloud_data_status),
        }
        if self.vpd_kpa is not None:
            out["vpd_kpa"] = round(float(self.vpd_kpa), 3)
        if self.soil_moisture is not None:
            out["soil_moisture"] = round(float(self.soil_moisture), 4)
        return out


def _canonical_matrix(mat: list[list[float]]) -> list[list[float]]:
    return [[float(v) for v in row] for row in mat]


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
    nonce: str = ""
    deadline_utc: str = ""
    netuid: int = 781
    validator_hotkey: str = ""
    fuel_grid: list[list[float]] | None = None  # Optional 21x21 Sentinel-2 burnable fuel load [0..1]

    def __post_init__(self) -> None:
        if not self.nonce:
            self.nonce = secrets.token_hex(8)
        if not self.deadline_utc and self.t0_utc:
            try:
                t0_dt = datetime.fromisoformat(self.t0_utc)
                if t0_dt.tzinfo is None:
                    t0_dt = t0_dt.replace(tzinfo=timezone.utc)
                dl = t0_dt + timedelta(hours=max(0.5, float(self.horizon_hours))) - timedelta(minutes=30)
                self.deadline_utc = dl.isoformat()
            except Exception:
                self.deadline_utc = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "round_id": str(self.round_id),
            "cluster_id": str(self.cluster_id),
            "region": str(self.region),
            "location_name": str(self.location_name or self.region),
            "center_lat": round(float(self.center_lat), 5),
            "center_lon": round(float(self.center_lon), 5),
            "t0_utc": str(self.t0_utc),
            "horizon_hours": round(float(self.horizon_hours), 2),
            "grid_size": int(self.grid_size),
            "cell_size_km": round(float(self.cell_size_km), 4),
            "fire_grid_t0": _canonical_matrix(self.fire_grid_t0),
            "frp_grid_t0": _canonical_matrix(self.frp_grid_t0),
            "elevation_grid": _canonical_matrix(self.elevation_grid),
            "weather": self.weather.to_dict(),
            "active_pixel_count": int(self.active_pixel_count),
            "max_frp": round(float(self.max_frp), 2),
            "nonce": str(self.nonce),
            "deadline_utc": str(self.deadline_utc),
            "netuid": int(self.netuid),
            "validator_hotkey": str(self.validator_hotkey),
        }
        if self.fuel_grid is not None:
            out["fuel_grid"] = _canonical_matrix(self.fuel_grid)
        return out

    def compute_challenge_hash(self) -> str:
        """Canonical SHA-256 hash binding the full challenge content, nonce, validator, and netuid."""
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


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
    source: str = "local"                 # "remote" | "local" | "missing"
    arrival_ms: float | None = None       # Monotonic arrival offset from shared fan-out start
    signature: str = ""
    challenge_hash: str = ""
    received_at_utc: str = ""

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
        if self.arrival_ms is None:
            self.arrival_ms = float(self.latency_ms)


@dataclass
class ForecastReceipt:
    """Validator-side pre-outcome commitment receipt stored before satellite overpass T1."""

    round_id: str
    challenge_hash: str
    cluster_id: str
    t0_utc: str
    horizon_hours: float
    deadline_utc: str
    uid: int
    hotkey: str
    miner_name: str
    model_family: str
    commitment_hash: str
    signature: str
    submitted_at_utc: str
    received_at_utc: str
    latency_ms: float
    arrival_ms: float
    source: str
    prob_grid: list[list[float]]
    commit_block: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "challenge_hash": self.challenge_hash,
            "cluster_id": self.cluster_id,
            "t0_utc": self.t0_utc,
            "horizon_hours": round(self.horizon_hours, 2),
            "deadline_utc": self.deadline_utc,
            "uid": int(self.uid),
            "hotkey": self.hotkey,
            "miner_name": self.miner_name,
            "model_family": self.model_family,
            "commitment_hash": self.commitment_hash,
            "signature": self.signature,
            "submitted_at_utc": self.submitted_at_utc,
            "received_at_utc": self.received_at_utc,
            "latency_ms": round(self.latency_ms, 2),
            "arrival_ms": round(self.arrival_ms, 2),
            "source": self.source,
            "prob_grid": self.prob_grid,
            "commit_block": self.commit_block,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ForecastReceipt":
        return cls(
            round_id=str(data["round_id"]),
            challenge_hash=str(data["challenge_hash"]),
            cluster_id=str(data["cluster_id"]),
            t0_utc=str(data["t0_utc"]),
            horizon_hours=float(data["horizon_hours"]),
            deadline_utc=str(data["deadline_utc"]),
            uid=int(data["uid"]),
            hotkey=str(data["hotkey"]),
            miner_name=str(data["miner_name"]),
            model_family=str(data["model_family"]),
            commitment_hash=str(data["commitment_hash"]),
            signature=str(data.get("signature", "")),
            submitted_at_utc=str(data["submitted_at_utc"]),
            received_at_utc=str(data["received_at_utc"]),
            latency_ms=float(data["latency_ms"]),
            arrival_ms=float(data.get("arrival_ms", data["latency_ms"])),
            source=str(data.get("source", "local")),
            prob_grid=data["prob_grid"],
            commit_block=data.get("commit_block"),
        )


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
    source: str = "local"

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
            "source": self.source,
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
    cloud_data_status: str = "observed"
    commit_block_estimated: bool = False
    settlement_mode: str = "pre_committed"  # "pre_committed" | "historical_bootstrap"

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "cluster_id": self.cluster_id,
            "region": self.region,
            "location_name": self.location_name or self.region,
            "center_lat": round(self.center_lat, 5),
            "center_lon": round(self.center_lon, 5),
            "t0_utc": format_utc_z(self.t0_utc),
            "t1_utc": format_utc_z(self.t1_utc),
            "horizon_hours": round(self.horizon_hours, 2),
            "voided": self.voided,
            "void_reason": self.void_reason,
            "cloud_cover_pct": round(self.cloud_cover_pct, 1),
            "cloud_data_status": self.cloud_data_status,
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
            "commit_block_estimated": self.commit_block_estimated,
            "set_weights_tx": self.set_weights_tx,
            "settlement_mode": self.settlement_mode,
            "t0_anchors": self.t0_anchors,
        }
