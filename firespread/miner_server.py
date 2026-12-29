"""Standalone FastAPI HTTP Miner Server for FireSpread Bittensor Subnet (NetUID 781).

Post-audit hardened (B-03, B-04, B-06):
- Strict request body cap (256 KB middleware) BEFORE JSON parsing (prevents OOM/DoS).
- Strict Pydantic validation: grid_size == 21, exact 21x21 finite grids, bounded scalars/strings.
- Full feature parity: WeatherPayload includes `antecedent_rain_72h_mm`.
- Two-way sr25519 authentication: request signature binds challenge_hash, target uid/hotkey,
  and replay nonce; response signature binds challenge_hash, netuid, validator_hotkey, nonce, deadline.
- Lightweight per-client sliding-window rate limiter.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any

from bittensor.wallet import Keypair
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from firespread.config import GRID_SIZE, MAX_PAYLOAD_BYTES, MAX_STRING_LEN
from firespread.miners.base import BaseFireMiner
from firespread.network import (
    PROTOCOL_VERSION,
    sign_forecast_commitment,
    verify_validator_request,
)
from firespread.protocol import FireChallenge, MinerForecast, WeatherContext


def _check_matrix(mat: list[list[float]], name: str, lo: float | None = None, hi: float | None = None) -> list[list[float]]:
    if len(mat) != GRID_SIZE:
        raise ValueError(f"{name} must have exactly {GRID_SIZE} rows")
    for row in mat:
        if len(row) != GRID_SIZE:
            raise ValueError(f"{name} must have exactly {GRID_SIZE} columns")
        for v in row:
            if not math.isfinite(v):
                raise ValueError(f"{name} contains non-finite value")
            if lo is not None and v < lo:
                raise ValueError(f"{name} value {v} < {lo}")
            if hi is not None and v > hi:
                raise ValueError(f"{name} value {v} > {hi}")
    return mat


class WeatherPayload(BaseModel):
    temp_c: float = Field(ge=-90.0, le=80.0)
    rh_pct: float = Field(ge=0.0, le=100.0)
    wind_speed_kmh: float = Field(ge=0.0, le=400.0)
    wind_to_deg: float = Field(ge=-360.0, le=720.0)
    ux: float = Field(ge=-400.0, le=400.0)
    uy: float = Field(ge=-400.0, le=400.0)
    cloud_cover_pct: float = Field(ge=0.0, le=100.0)
    precip_mm: float = Field(default=0.0, ge=0.0, le=2000.0)
    antecedent_rain_72h_mm: float = Field(default=0.0, ge=0.0, le=5000.0)
    cloud_data_status: str = Field(default="observed", max_length=32)
    vpd_kpa: float | None = Field(default=None, ge=0.0, le=20.0)
    soil_moisture: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _finite_floats(self) -> "WeatherPayload":
        for fname in (
            "temp_c",
            "rh_pct",
            "wind_speed_kmh",
            "wind_to_deg",
            "ux",
            "uy",
            "cloud_cover_pct",
            "precip_mm",
            "antecedent_rain_72h_mm",
        ):
            if not math.isfinite(getattr(self, fname)):
                raise ValueError(f"weather.{fname} must be finite")
        for opt_name in ("vpd_kpa", "soil_moisture"):
            val = getattr(self, opt_name)
            if val is not None and not math.isfinite(val):
                raise ValueError(f"weather.{opt_name} must be finite")
        return self


class ChallengePayload(BaseModel):
    round_id: str = Field(min_length=1, max_length=MAX_STRING_LEN)
    cluster_id: str = Field(min_length=1, max_length=MAX_STRING_LEN)
    region: str = Field(min_length=1, max_length=MAX_STRING_LEN)
    location_name: str = Field(default="", max_length=MAX_STRING_LEN)
    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lon: float = Field(ge=-180.0, le=180.0)
    t0_utc: str = Field(min_length=1, max_length=64)
    horizon_hours: float = Field(default=12.0, gt=0.0, le=48.0)
    grid_size: int = Field(default=GRID_SIZE, ge=GRID_SIZE, le=GRID_SIZE)
    cell_size_km: float = Field(default=1.0, gt=0.1, le=10.0)
    fire_grid_t0: list[list[float]]
    frp_grid_t0: list[list[float]]
    elevation_grid: list[list[float]]
    weather: WeatherPayload
    active_pixel_count: int = Field(default=0, ge=0, le=100000)
    max_frp: float = Field(default=0.0, ge=0.0, le=100000.0)
    nonce: str = Field(default="", max_length=128)
    deadline_utc: str = Field(default="", max_length=64)
    netuid: int = Field(default=781, ge=0, le=65535)
    validator_hotkey: str = Field(default="", max_length=128)
    fuel_grid: list[list[float]] | None = None

    @field_validator("fire_grid_t0")
    @classmethod
    def _val_fire_grid(cls, v: list[list[float]]) -> list[list[float]]:
        return _check_matrix(v, "fire_grid_t0", lo=0.0, hi=1.0)

    @field_validator("frp_grid_t0")
    @classmethod
    def _val_frp_grid(cls, v: list[list[float]]) -> list[list[float]]:
        return _check_matrix(v, "frp_grid_t0", lo=0.0, hi=100000.0)

    @field_validator("elevation_grid")
    @classmethod
    def _val_elev_grid(cls, v: list[list[float]]) -> list[list[float]]:
        return _check_matrix(v, "elevation_grid", lo=-500.0, hi=9000.0)

    @field_validator("fuel_grid")
    @classmethod
    def _val_fuel_grid(cls, v: list[list[float]] | None) -> list[list[float]] | None:
        if v is None:
            return None
        return _check_matrix(v, "fuel_grid", lo=0.0, hi=1.0)


class SignedForecastResponse(BaseModel):
    protocol: str = Field(default=PROTOCOL_VERSION)
    uid: int
    hotkey: str
    miner_name: str
    model_family: str
    round_id: str
    challenge_hash: str
    prob_grid: list[list[float]]
    submitted_at_utc: str
    commitment_hash: str
    signature: str


class StreamingBodyLimitMiddleware:
    """Pure ASGI middleware enforcing max_body_bytes DURING streaming (never buffers oversized chunked bodies, B-06)."""

    def __init__(self, app: Any, max_body_bytes: int = MAX_PAYLOAD_BYTES) -> None:
        self.app = app
        self.max_body_bytes = int(max_body_bytes)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        # Fast-reject declared Content-Length > max_body_bytes before reading any bytes
        for k, v in scope.get("headers", []):
            if k.lower() == b"content-length":
                try:
                    if int(v.decode("ascii")) > self.max_body_bytes:
                        resp = JSONResponse(status_code=413, content={"detail": "Payload too large"})
                        await resp(scope, receive, send)
                        return
                except ValueError:
                    resp = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length"})
                    await resp(scope, receive, send)
                    return

        # Stream-read at most max_body_bytes before invoking FastAPI so chunked oversize
        # payloads on ANY HTTP method are aborted immediately with HTTP 413 (never swallowed as 400/500).
        chunks: list[bytes] = []
        bytes_read = 0
        while True:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                return
            if msg_type != "http.request":
                break
            chunk = message.get("body", b"")
            if chunk:
                bytes_read += len(chunk)
                if bytes_read > self.max_body_bytes:
                    resp = JSONResponse(status_code=413, content={"detail": "Payload too large"})
                    await resp(scope, receive, send)
                    return
                chunks.append(chunk)
            if not message.get("more_body", False):
                break

        full_body = b"".join(chunks)
        sent_body = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(scope, replay_receive, send)


def create_miner_app(
    miner: BaseFireMiner,
    signing_keypair: Keypair,
    require_validator_sig: bool = True,
    allowed_validators: set[str] | None = None,
    max_body_bytes: int = MAX_PAYLOAD_BYTES,
    rate_limit_per_min: int = 120,
    allow_any_signed_validator: bool = False,
) -> FastAPI:
    """Create a hardened FastAPI app serving cryptographically signed FireSpread forecasts.

    Security defaults (B-03 + B-06):
    - `require_validator_sig=True` and `allowed_validators` is FAIL-CLOSED: if `allowed_validators`
      is None or empty (and `allow_any_signed_validator=False`), all requests receive HTTP 401.
    - `StreamingBodyLimitMiddleware` enforces `max_body_bytes` mid-stream so chunked payloads are
      terminated immediately without buffering megabytes in memory.
    - `elevation_grid` must be a strict 21x21 finite matrix (empty `[]` returns HTTP 422).
    """
    app = FastAPI(
        title=f"FireSpread Miner — {miner.miner_name}",
        version="0.2.0",
        description="Bittensor NetUID 781 Wildfire Spread Forecasting Miner Node",
    )

    hotkey_ss58 = signing_keypair.ss58_address
    miner.hotkey = hotkey_ss58
    seen_nonces: dict[str, float] = {}
    rate_buckets: dict[str, deque[float]] = defaultdict(deque)

    @app.middleware("http")
    async def _guard_rate(request: Request, call_next: Any) -> Any:
        # 2. Per-client sliding-window rate limit on /v1/forecast
        if request.url.path == "/v1/forecast" and rate_limit_per_min > 0:
            client_key = request.headers.get("x-firespread-validator") or (
                request.client.host if request.client else "unknown"
            )
            now_m = time.monotonic()
            q = rate_buckets[client_key]
            while q and (now_m - q[0]) > 60.0:
                q.popleft()
            if len(q) >= rate_limit_per_min:
                return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"})
            q.append(now_m)

        return await call_next(request)

    # 1. Pure ASGI streaming body cap registered LAST so it runs OUTERMOST (Starlette LIFO) (B-06)
    app.add_middleware(StreamingBodyLimitMiddleware, max_body_bytes=max_body_bytes)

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
            "allowlist_configured": allowed_validators is not None and len(allowed_validators) > 0,
        }

    @app.post("/v1/forecast", response_model=SignedForecastResponse)
    def forecast(
        payload: ChallengePayload,
        x_firespread_validator: str | None = Header(default=None),
        x_firespread_timestamp: str | None = Header(default=None),
        x_firespread_signature: str | None = Header(default=None),
        x_firespread_nonce: str | None = Header(default=None),
        x_firespread_target_uid: str | None = Header(default=None),
        x_firespread_target_hotkey: str | None = Header(default=None),
    ) -> SignedForecastResponse:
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
            nonce=payload.nonce,
            deadline_utc=payload.deadline_utc,
            netuid=payload.netuid,
            validator_hotkey=payload.validator_hotkey,
            fuel_grid=payload.fuel_grid,
        )
        ch_hash = ch.compute_challenge_hash()

        if require_validator_sig:
            # B-03: Fail-closed allowlist distinguishing unconfigured (None) vs explicitly empty (set())
            if not allow_any_signed_validator:
                if allowed_validators is None:
                    raise HTTPException(
                        status_code=401,
                        detail="Validator allowlist not configured (fail-closed; pass --allowed-validators or --allow-unsigned-dev)",
                    )
                if len(allowed_validators) == 0:
                    raise HTTPException(status_code=401, detail="Validator allowlist is empty")
            if x_firespread_target_uid is not None:
                try:
                    if int(x_firespread_target_uid) != int(miner.uid):
                        raise HTTPException(status_code=401, detail="Target UID mismatch")
                except ValueError:
                    raise HTTPException(status_code=401, detail="Invalid Target UID header")
            if x_firespread_target_hotkey is not None and x_firespread_target_hotkey != hotkey_ss58:
                raise HTTPException(status_code=401, detail="Target hotkey mismatch")
            if payload.validator_hotkey and x_firespread_validator and payload.validator_hotkey != x_firespread_validator:
                raise HTTPException(status_code=401, detail="Validator hotkey mismatch between header and body")

            ok = verify_validator_request(
                round_id=ch.round_id,
                validator_hotkey=x_firespread_validator or "",
                timestamp_iso=x_firespread_timestamp or "",
                signature_hex=x_firespread_signature or "",
                allowed_validators=allowed_validators,
                challenge_hash=ch_hash,
                target_uid=miner.uid,
                target_hotkey=hotkey_ss58,
                request_nonce=x_firespread_nonce or "",
                seen_nonces=seen_nonces,
                allow_any_signed_validator=allow_any_signed_validator,
            )
            if not ok:
                raise HTTPException(status_code=401, detail="Invalid, replayed, or unauthorized validator signature")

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
            source="remote",
            challenge_hash=ch_hash,
        )
        sig_hex = sign_forecast_commitment(
            keypair=signing_keypair,
            round_id=ch.round_id,
            uid=miner.uid,
            commitment_hash=fc.commitment_hash,
            submitted_at_utc=submitted_at,
            challenge_hash=ch_hash,
            netuid=ch.netuid,
            validator_hotkey=ch.validator_hotkey,
            nonce=ch.nonce,
            deadline_utc=ch.deadline_utc,
        )
        return SignedForecastResponse(
            uid=miner.uid,
            hotkey=hotkey_ss58,
            miner_name=miner.miner_name,
            model_family=miner.model_family,
            round_id=ch.round_id,
            challenge_hash=ch_hash,
            prob_grid=fc.prob_grid,
            submitted_at_utc=submitted_at,
            commitment_hash=fc.commitment_hash,
            signature=sig_hex,
        )

    return app
