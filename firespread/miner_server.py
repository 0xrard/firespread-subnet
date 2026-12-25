"""Standalone FastAPI HTTP Miner Server for FireSpread Bittensor Subnet (NetUID 781).

External miners can plug in ANY forecasting model subclassing `BaseFireMiner` (PyTorch, JAX,
XGBoost, Rothermel physics, satellite fusion) and serve signed sr25519 forecasts over HTTP.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from bittensor.wallet import Keypair
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from firespread.miners.base import BaseFireMiner
from firespread.network import (
    PROTOCOL_VERSION,
    sign_forecast_commitment,
    verify_validator_request,
)
from firespread.protocol import FireChallenge, MinerForecast, WeatherContext


class WeatherPayload(BaseModel):
    temp_c: float
    rh_pct: float
    wind_speed_kmh: float
    wind_to_deg: float
    ux: float
    uy: float
    cloud_cover_pct: float
    precip_mm: float


class ChallengePayload(BaseModel):
    round_id: str
    cluster_id: str
    region: str
    location_name: str = ""
    center_lat: float
    center_lon: float
    t0_utc: str
    horizon_hours: float = 12.0
    grid_size: int = 21
    cell_size_km: float = 1.0
    fire_grid_t0: list[list[float]]
    frp_grid_t0: list[list[float]]
    elevation_grid: list[list[float]]
    weather: WeatherPayload
    active_pixel_count: int = 0
    max_frp: float = 0.0


class SignedForecastResponse(BaseModel):
    protocol: str = Field(default=PROTOCOL_VERSION)
    uid: int
    hotkey: str
    miner_name: str
    model_family: str
    round_id: str
    prob_grid: list[list[float]]
    submitted_at_utc: str
    commitment_hash: str
    signature: str


def create_miner_app(
    miner: BaseFireMiner,
    signing_keypair: Keypair,
    require_validator_sig: bool = False,
    allowed_validators: set[str] | None = None,
) -> FastAPI:
    """Create a FastAPI app serving cryptographically signed FireSpread forecasts."""
    app = FastAPI(
        title=f"FireSpread Miner — {miner.miner_name}",
        version="0.1.0",
        description="Bittensor NetUID 781 Wildfire Spread Forecasting Miner Node",
    )

    hotkey_ss58 = signing_keypair.ss58_address
    miner.hotkey = hotkey_ss58

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "protocol": PROTOCOL_VERSION,
            "uid": miner.uid,
            "hotkey": hotkey_ss58,
            "miner_name": miner.miner_name,
            "model_family": miner.model_family,
            "require_validator_sig": require_validator_sig,
        }

    @app.post("/v1/forecast", response_model=SignedForecastResponse)
    def forecast(
        payload: ChallengePayload,
        x_firespread_validator: str | None = Header(default=None),
        x_firespread_timestamp: str | None = Header(default=None),
        x_firespread_signature: str | None = Header(default=None),
    ) -> SignedForecastResponse:
        if require_validator_sig:
            ok = verify_validator_request(
                round_id=payload.round_id,
                validator_hotkey=x_firespread_validator or "",
                timestamp_iso=x_firespread_timestamp or "",
                signature_hex=x_firespread_signature or "",
                allowed_validators=allowed_validators,
            )
            if not ok:
                raise HTTPException(status_code=401, detail="Invalid or missing validator sr25519 signature")

        ch = FireChallenge(
            round_id=payload.round_id,
            cluster_id=payload.cluster_id,
            region=payload.region,
            location_name=payload.location_name or payload.region,
            center_lat=payload.center_lat,
            center_lon=payload.center_lon,
            t0_utc=payload.t0_utc,
            horizon_hours=payload.horizon_hours,
            grid_size=payload.grid_size,
            cell_size_km=payload.cell_size_km,
            fire_grid_t0=payload.fire_grid_t0,
            frp_grid_t0=payload.frp_grid_t0,
            elevation_grid=payload.elevation_grid,
            weather=WeatherContext(**payload.weather.model_dump()),
            active_pixel_count=payload.active_pixel_count,
            max_frp=payload.max_frp,
        )

        grid = miner.predict_grid(ch)
        submitted_at = datetime.now(timezone.utc).isoformat()
        fc = MinerForecast(
            uid=miner.uid,
            hotkey=hotkey_ss58,
            miner_name=miner.miner_name,
            model_family=miner.model_family,
            round_id=ch.round_id,
            prob_grid=grid,
            latency_ms=0.0,
            submitted_at_utc=submitted_at,
        )
        sig_hex = sign_forecast_commitment(
            keypair=signing_keypair,
            round_id=ch.round_id,
            uid=miner.uid,
            commitment_hash=fc.commitment_hash,
            submitted_at_utc=submitted_at,
        )
        return SignedForecastResponse(
            uid=miner.uid,
            hotkey=hotkey_ss58,
            miner_name=miner.miner_name,
            model_family=miner.model_family,
            round_id=ch.round_id,
            prob_grid=fc.prob_grid,
            submitted_at_utc=submitted_at,
            commitment_hash=fc.commitment_hash,
            signature=sig_hex,
        )

    return app
