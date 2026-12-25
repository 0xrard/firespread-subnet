"""Cryptographically signed HTTP network protocol for FireSpread Bittensor miners & validators.

Implements:
- Deterministic commitment & sr25519 hotkey signing/verification (Bittensor Keypair).
- Optional validator request authentication to protect miners from unauthorized spam.
- Strict payload validation (21x21 finite probabilities in [0, 1] + SHA-256 commitment match).
- Concurrent HTTP fan-out client measuring real network latency for timeliness scoring.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import httpx
from bittensor.wallet import Keypair

from firespread.config import GRID_SIZE, LATENCY_HARD_MS
from firespread.protocol import FireChallenge, MinerForecast

PROTOCOL_VERSION = "firespread/v1"


def canonical_forecast_bytes(
    round_id: str,
    uid: int,
    hotkey: str,
    commitment_hash: str,
    submitted_at_utc: str,
) -> bytes:
    """Deterministic payload bytes signed by a miner's Bittensor sr25519 hotkey."""
    payload = {
        "protocol": PROTOCOL_VERSION,
        "round_id": str(round_id),
        "uid": int(uid),
        "hotkey": str(hotkey),
        "commitment_hash": str(commitment_hash),
        "submitted_at_utc": str(submitted_at_utc),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_forecast_commitment(
    keypair: Keypair,
    round_id: str,
    uid: int,
    commitment_hash: str,
    submitted_at_utc: str,
) -> str:
    """Sign a forecast commitment with the miner's sr25519 hotkey and return hex signature."""
    msg = canonical_forecast_bytes(
        round_id=round_id,
        uid=uid,
        hotkey=keypair.ss58_address,
        commitment_hash=commitment_hash,
        submitted_at_utc=submitted_at_utc,
    )
    sig = keypair.sign(msg)
    return sig.hex() if isinstance(sig, (bytes, bytearray)) else str(sig)


def verify_forecast_signature(
    hotkey_ss58: str,
    round_id: str,
    uid: int,
    commitment_hash: str,
    submitted_at_utc: str,
    signature_hex: str,
) -> bool:
    """Verify a miner's sr25519 hotkey signature over its forecast commitment."""
    if not hotkey_ss58 or not signature_hex:
        return False
    try:
        kp = Keypair(ss58_address=hotkey_ss58)
        msg = canonical_forecast_bytes(
            round_id=round_id,
            uid=uid,
            hotkey=hotkey_ss58,
            commitment_hash=commitment_hash,
            submitted_at_utc=submitted_at_utc,
        )
        sig_bytes = bytes.fromhex(signature_hex.removeprefix("0x"))
        return bool(kp.verify(msg, sig_bytes))
    except Exception:
        return False


def canonical_request_bytes(round_id: str, validator_hotkey: str, timestamp_iso: str) -> bytes:
    payload = {
        "protocol": PROTOCOL_VERSION,
        "type": "challenge_request",
        "round_id": str(round_id),
        "validator": str(validator_hotkey),
        "timestamp": str(timestamp_iso),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_validator_request(keypair: Keypair, round_id: str, timestamp_iso: str | None = None) -> dict[str, str]:
    """Build signed authentication headers for validator -> miner HTTP requests."""
    ts = timestamp_iso or datetime.now(timezone.utc).isoformat()
    msg = canonical_request_bytes(round_id, keypair.ss58_address, ts)
    sig = keypair.sign(msg)
    sig_hex = sig.hex() if isinstance(sig, (bytes, bytearray)) else str(sig)
    return {
        "X-FireSpread-Protocol": PROTOCOL_VERSION,
        "X-FireSpread-Validator": keypair.ss58_address,
        "X-FireSpread-Timestamp": ts,
        "X-FireSpread-Signature": sig_hex,
    }


def verify_validator_request(
    round_id: str,
    validator_hotkey: str,
    timestamp_iso: str,
    signature_hex: str,
    max_age_seconds: float = 180.0,
    allowed_validators: set[str] | None = None,
) -> bool:
    """Verify a validator's sr25519 request signature and freshness window."""
    if not validator_hotkey or not timestamp_iso or not signature_hex:
        return False
    if allowed_validators is not None and validator_hotkey not in allowed_validators:
        return False
    try:
        dt = datetime.fromisoformat(timestamp_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = abs((datetime.now(timezone.utc) - dt).total_seconds())
        if age > max_age_seconds:
            return False
        kp = Keypair(ss58_address=validator_hotkey)
        msg = canonical_request_bytes(round_id, validator_hotkey, timestamp_iso)
        sig_bytes = bytes.fromhex(signature_hex.removeprefix("0x"))
        return bool(kp.verify(msg, sig_bytes))
    except Exception:
        return False


def validate_prob_grid(grid: Any, expected_size: int = GRID_SIZE) -> list[list[float]]:
    """Strictly validate that a miner's returned probability grid is (N x N) finite floats in [0, 1]."""
    if not isinstance(grid, list) or len(grid) != expected_size:
        raise ValueError(f"Expected {expected_size} rows in prob_grid")
    clean: list[list[float]] = []
    for row in grid:
        if not isinstance(row, list) or len(row) != expected_size:
            raise ValueError(f"Expected {expected_size} columns in every row of prob_grid")
        clean_row: list[float] = []
        for v in row:
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
                raise ValueError(f"Invalid probability value {v!r}; must be finite float in [0.0, 1.0]")
            clean_row.append(round(fv, 4))
        clean.append(clean_row)
    return clean


class FireSpreadNetworkClient:
    """Queries live HTTP FireSpread miners in parallel and verifies sr25519 hotkey signatures."""

    def __init__(
        self,
        validator_keypair: Keypair | None = None,
        timeout_s: float = (LATENCY_HARD_MS / 1000.0) + 0.5,
        verify_signatures: bool = True,
    ) -> None:
        self.validator_keypair = validator_keypair
        self.timeout_s = timeout_s
        self.verify_signatures = verify_signatures

    def query_single_miner(
        self,
        endpoint: str,
        expected_uid: int,
        expected_hotkey: str,
        challenge: FireChallenge,
        client: httpx.Client | None = None,
    ) -> MinerForecast | None:
        """Send FireChallenge to one miner HTTP endpoint and cryptographically verify its response."""
        url = endpoint.rstrip("/") + "/v1/forecast"
        headers = {"Content-Type": "application/json", "X-FireSpread-Protocol": PROTOCOL_VERSION}
        if self.validator_keypair is not None:
            headers.update(sign_validator_request(self.validator_keypair, challenge.round_id))

        body = challenge.to_dict()
        t0 = time.perf_counter()
        try:
            if client is not None:
                resp = client.post(url, json=body, headers=headers, timeout=self.timeout_s)
            else:
                with httpx.Client(timeout=self.timeout_s) as tmp_client:
                    resp = tmp_client.post(url, json=body, headers=headers)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                return None
            data = resp.json()
        except Exception:
            return None

        return self._parse_and_verify(
            data=data,
            expected_uid=expected_uid,
            expected_hotkey=expected_hotkey,
            challenge=challenge,
            latency_ms=latency_ms,
        )

    def _parse_and_verify(
        self,
        data: dict[str, Any],
        expected_uid: int,
        expected_hotkey: str,
        challenge: FireChallenge,
        latency_ms: float,
    ) -> MinerForecast | None:
        try:
            resp_uid = int(data["uid"])
            resp_hk = str(data["hotkey"])
            resp_round = str(data["round_id"])
            submitted_at = str(data["submitted_at_utc"])
            claimed_hash = str(data["commitment_hash"])
            sig_hex = str(data.get("signature", ""))
            prob_grid = validate_prob_grid(data["prob_grid"], expected_size=challenge.grid_size)
        except Exception:
            return None

        if resp_uid != expected_uid or resp_hk != expected_hotkey or resp_round != challenge.round_id:
            return None

        fc = MinerForecast(
            uid=resp_uid,
            hotkey=resp_hk,
            miner_name=str(data.get("miner_name", f"Miner-{resp_uid}")),
            model_family=str(data.get("model_family", "External Bittensor Miner")),
            round_id=resp_round,
            prob_grid=prob_grid,
            latency_ms=round(latency_ms, 2),
            submitted_at_utc=submitted_at,
            commitment_hash="",
        )
        # Recompute SHA-256 commitment over the received grid and verify exact match
        if fc.commitment_hash != claimed_hash:
            return None

        if self.verify_signatures:
            ok = verify_forecast_signature(
                hotkey_ss58=expected_hotkey,
                round_id=challenge.round_id,
                uid=expected_uid,
                commitment_hash=fc.commitment_hash,
                submitted_at_utc=submitted_at,
                signature_hex=sig_hex,
            )
            if not ok:
                return None

        return fc

    def query_miners(
        self,
        targets: list[tuple[int, str, str]],
        challenge: FireChallenge,
    ) -> dict[int, MinerForecast]:
        """Fan out FireChallenge concurrently to `[(uid, hotkey, endpoint), ...]`."""
        results: dict[int, MinerForecast] = {}
        if not targets:
            return results

        with ThreadPoolExecutor(max_workers=min(16, len(targets))) as pool:
            futs = {
                pool.submit(self.query_single_miner, ep, uid, hk, challenge): uid
                for uid, hk, ep in targets
            }
            for fut in as_completed(futs):
                uid = futs[fut]
                try:
                    fc = fut.result()
                    if fc is not None:
                        results[uid] = fc
                except Exception:
                    continue
        return results
