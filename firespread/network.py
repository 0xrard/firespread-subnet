"""Cryptographically signed HTTP network protocol for FireSpread Bittensor miners & validators.

Post-audit hardened (A4, B-03, B-04, B-07):
- Two-way sr25519 signatures binding full challenge_hash, target uid/hotkey, validator_hotkey,
  netuid, nonce, and deadline_utc (prevents cross-challenge and cross-validator replays).
- Freshness enforcement on BOTH validator requests and miner `submitted_at_utc` timestamps.
- Monotonic arrival timestamps (`arrival_ms`) recorded from a shared fan-out start clock
  instead of per-request duration (eliminates ThreadPool queue inversion bugs).
- Strict 4.0s per-miner timeout matching LATENCY_HARD_MS + 10.0s round total deadline.
- Public-IP SSRF guard on endpoints + streaming 256 KB response size cap + 128-char string caps.
"""

from __future__ import annotations

import ipaddress
import json
import math
import secrets
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import urlparse

import httpx
from bittensor.wallet import Keypair

from firespread.chain import is_public_routable_ip
from firespread.config import (
    GRID_SIZE,
    LATENCY_HARD_MS,
    MAX_PAYLOAD_BYTES,
    MAX_STRING_LEN,
    ROUND_TOTAL_DEADLINE_S,
)
from firespread.protocol import FireChallenge, MinerForecast

PROTOCOL_VERSION = "firespread/v2"


def _sanitize_label(val: Any, fallback: str) -> str:
    s = str(val or "").strip()
    if not s:
        return fallback
    return s[:MAX_STRING_LEN]


def _parse_iso_utc(iso_str: str) -> datetime | None:
    if not iso_str or not isinstance(iso_str, str) or len(iso_str) > 64:
        return None
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _default_dns_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr and isinstance(sockaddr[0], str):
            ips.append(sockaddr[0])
    return ips


def resolve_and_pin_http_endpoint(
    endpoint: str,
    path: str = "/v1/forecast",
    allow_private: bool = False,
    resolver: Callable[[str, int], list[str]] | None = None,
) -> tuple[str, str, str] | None:
    """Resolve & validate an HTTP(S) endpoint once, returning `(pinned_url, host_header, orig_host)` (B-07).

    Eliminates TOCTOU DNS rebinding by pinning the validated IP literal directly into the request
    URL so the HTTP client connects to that exact IP without issuing a second DNS lookup.
    Never raises ValueError on invalid/out-of-range ports (e.g. `:99999`) or malformed URLs.
    """
    if not endpoint or not isinstance(endpoint, str):
        return None
    try:
        parsed = urlparse(endpoint)
        port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return None
    except Exception:
        return None

    if parsed.scheme not in {"http", "https"}:
        return None
    host = parsed.hostname or ""
    if not host:
        return None
    if port < 1 or port > 65535:
        return None

    pinned_ip: str | None = None
    try:
        ipaddress.ip_address(host)
        if not allow_private and not is_public_routable_ip(host):
            return None
        pinned_ip = host
    except ValueError:
        # Hostname: validate name rules, resolve ONCE, require EVERY IP public (unless allow_private)
        low = host.lower().rstrip(".")
        if not allow_private:
            if (
                not low
                or "." not in low
                or low in {"localhost", "localhost.localdomain"}
                or low.endswith((".local", ".internal"))
            ):
                return None

        resolve_fn = resolver or _default_dns_resolver
        try:
            resolved_ips = resolve_fn(host, port)
        except Exception:
            return None
        if not resolved_ips:
            return None
        if not allow_private and not all(is_public_routable_ip(ip) for ip in resolved_ips):
            return None
        pinned_ip = str(resolved_ips[0])

    ip_literal = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    base_path = parsed.path.rstrip("/")
    full_path = f"{base_path}{path}" if path else (base_path or "/")
    default_port = 443 if parsed.scheme == "https" else 80
    pinned_url = f"{parsed.scheme}://{ip_literal}:{port}{full_path}"
    orig_host_fmt = f"[{host}]" if ":" in host else host
    host_header = f"{orig_host_fmt}:{port}" if port != default_port else orig_host_fmt
    return pinned_url, host_header, host


def validate_http_endpoint(
    endpoint: str,
    allow_private: bool = False,
    resolver: Callable[[str, int], list[str]] | None = None,
) -> bool:
    """Validate scheme, host, DNS resolution (all resolved IPs public), and TCP port 1..65535 (B-07).

    Never raises ValueError on invalid/out-of-range ports (e.g. `:99999`) or malformed URLs.
    """
    if allow_private:
        # Preserve local-dev/TestClient allowance even for synthetic hostnames like `testserver`
        if not endpoint or not isinstance(endpoint, str):
            return False
        try:
            parsed = urlparse(endpoint)
            port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
        except Exception:
            return False
        return parsed.scheme in {"http", "https"} and bool(parsed.hostname) and (1 <= port <= 65535)
    return resolve_and_pin_http_endpoint(endpoint, path="", allow_private=False, resolver=resolver) is not None


def canonical_forecast_bytes(
    round_id: str,
    uid: int,
    hotkey: str,
    commitment_hash: str,
    submitted_at_utc: str,
    challenge_hash: str = "",
    netuid: int = 781,
    validator_hotkey: str = "",
    nonce: str = "",
    deadline_utc: str = "",
) -> bytes:
    """Deterministic payload bytes signed by a miner's Bittensor sr25519 hotkey (B-04)."""
    payload = {
        "protocol": PROTOCOL_VERSION,
        "round_id": str(round_id),
        "challenge_hash": str(challenge_hash),
        "netuid": int(netuid),
        "validator_hotkey": str(validator_hotkey),
        "nonce": str(nonce),
        "deadline_utc": str(deadline_utc),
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
    challenge_hash: str = "",
    netuid: int = 781,
    validator_hotkey: str = "",
    nonce: str = "",
    deadline_utc: str = "",
) -> str:
    """Sign a forecast commitment bound to the exact challenge & validator (B-04)."""
    msg = canonical_forecast_bytes(
        round_id=round_id,
        uid=uid,
        hotkey=keypair.ss58_address,
        commitment_hash=commitment_hash,
        submitted_at_utc=submitted_at_utc,
        challenge_hash=challenge_hash,
        netuid=netuid,
        validator_hotkey=validator_hotkey,
        nonce=nonce,
        deadline_utc=deadline_utc,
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
    challenge_hash: str = "",
    netuid: int = 781,
    validator_hotkey: str = "",
    nonce: str = "",
    deadline_utc: str = "",
) -> bool:
    """Verify a miner's sr25519 hotkey signature over its challenge-bound forecast commitment."""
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
            challenge_hash=challenge_hash,
            netuid=netuid,
            validator_hotkey=validator_hotkey,
            nonce=nonce,
            deadline_utc=deadline_utc,
        )
        sig_bytes = bytes.fromhex(signature_hex.removeprefix("0x"))
        return bool(kp.verify(msg, sig_bytes))
    except Exception:
        return False


def canonical_request_bytes(
    round_id: str,
    validator_hotkey: str,
    timestamp_iso: str,
    challenge_hash: str = "",
    target_uid: int = 0,
    target_hotkey: str = "",
    request_nonce: str = "",
) -> bytes:
    """Deterministic request payload binding challenge body hash, target miner, and nonce (B-03)."""
    payload = {
        "protocol": PROTOCOL_VERSION,
        "type": "challenge_request",
        "round_id": str(round_id),
        "challenge_hash": str(challenge_hash),
        "target_uid": int(target_uid),
        "target_hotkey": str(target_hotkey),
        "request_nonce": str(request_nonce),
        "validator": str(validator_hotkey),
        "timestamp": str(timestamp_iso),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_validator_request(
    keypair: Keypair,
    round_id: str,
    timestamp_iso: str | None = None,
    challenge_hash: str = "",
    target_uid: int = 0,
    target_hotkey: str = "",
    request_nonce: str | None = None,
) -> dict[str, str]:
    """Build signed authentication headers bound to body hash, target miner, and nonce (B-03)."""
    ts = timestamp_iso or datetime.now(timezone.utc).isoformat()
    rnonce = request_nonce or secrets.token_hex(8)
    msg = canonical_request_bytes(
        round_id=round_id,
        validator_hotkey=keypair.ss58_address,
        timestamp_iso=ts,
        challenge_hash=challenge_hash,
        target_uid=target_uid,
        target_hotkey=target_hotkey,
        request_nonce=rnonce,
    )
    sig = keypair.sign(msg)
    sig_hex = sig.hex() if isinstance(sig, (bytes, bytearray)) else str(sig)
    return {
        "X-FireSpread-Protocol": PROTOCOL_VERSION,
        "X-FireSpread-Validator": keypair.ss58_address,
        "X-FireSpread-Timestamp": ts,
        "X-FireSpread-Nonce": rnonce,
        "X-FireSpread-Challenge-Hash": str(challenge_hash),
        "X-FireSpread-Target-Uid": str(int(target_uid)),
        "X-FireSpread-Target-Hotkey": str(target_hotkey),
        "X-FireSpread-Signature": sig_hex,
    }


_NONCE_LOCK = threading.Lock()


def verify_validator_request(
    round_id: str,
    validator_hotkey: str,
    timestamp_iso: str,
    signature_hex: str,
    max_age_seconds: float = 120.0,
    allowed_validators: set[str] | None = None,
    challenge_hash: str = "",
    target_uid: int = 0,
    target_hotkey: str = "",
    request_nonce: str = "",
    seen_nonces: dict[str, float] | None = None,
    allow_any_signed_validator: bool = False,
) -> bool:
    """Verify validator sr25519 request signature, fail-closed allowlist, freshness, target binding, and nonce (B-03)."""
    if not validator_hotkey or not timestamp_iso or not signature_hex:
        return False
    if not allow_any_signed_validator:
        if allowed_validators is None or len(allowed_validators) == 0:
            return False
        if validator_hotkey not in allowed_validators:
            return False
    elif allowed_validators is not None and validator_hotkey not in allowed_validators:
        return False
    dt = _parse_iso_utc(timestamp_iso)
    if dt is None:
        return False
    now_dt = datetime.now(timezone.utc)
    age = abs((now_dt - dt).total_seconds())
    if age > max_age_seconds:
        return False

    # Replay protection over (validator_hotkey, request_nonce) within freshness window.
    # A nonce is mandatory whenever replay tracking is active (empty nonce => replayable).
    nkey = f"{validator_hotkey}:{request_nonce}"
    if seen_nonces is not None:
        if not request_nonce:
            return False
        with _NONCE_LOCK:
            now_ts = time.monotonic()
            for k in [k for k, exp in seen_nonces.items() if exp < now_ts]:
                seen_nonces.pop(k, None)
            if nkey in seen_nonces:
                return False

    try:
        kp = Keypair(ss58_address=validator_hotkey)
        msg = canonical_request_bytes(
            round_id=round_id,
            validator_hotkey=validator_hotkey,
            timestamp_iso=timestamp_iso,
            challenge_hash=challenge_hash,
            target_uid=target_uid,
            target_hotkey=target_hotkey,
            request_nonce=request_nonce,
        )
        sig_bytes = bytes.fromhex(signature_hex.removeprefix("0x"))
        ok = bool(kp.verify(msg, sig_bytes))
    except Exception:
        return False

    if ok and seen_nonces is not None:
        with _NONCE_LOCK:
            if nkey in seen_nonces:
                return False
            seen_nonces[nkey] = time.monotonic() + max_age_seconds
    return ok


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


def _read_bounded_json(resp: httpx.Response, max_bytes: int) -> dict[str, Any] | None:
    """Read response bytes up to max_bytes and parse JSON (protects validator RAM against B-07)."""
    cl = resp.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > max_bytes:
                return None
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_bytes():
        total += len(chunk)
        if total > max_bytes:
            return None
        chunks.append(chunk)
    try:
        parsed = json.loads(b"".join(chunks).decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


class FireSpreadNetworkClient:
    """Queries live HTTP FireSpread miners in parallel with two-way sr25519 binding & SSRF/size guards."""

    def __init__(
        self,
        validator_keypair: Keypair | None = None,
        timeout_s: float = LATENCY_HARD_MS / 1000.0,
        verify_signatures: bool = True,
        allow_private_endpoints: bool = False,
        max_response_bytes: int = MAX_PAYLOAD_BYTES,
        round_deadline_s: float = ROUND_TOTAL_DEADLINE_S,
        max_timestamp_skew_s: float = 120.0,
        dns_resolver: Callable[[str, int], list[str]] | None = None,
    ) -> None:
        self.validator_keypair = validator_keypair
        # Strictly clamp timeout to LATENCY_HARD_MS (4.0s) so no >4.0s response enters consensus
        self.timeout_s = min(float(timeout_s), LATENCY_HARD_MS / 1000.0)
        self.verify_signatures = verify_signatures
        self.allow_private_endpoints = allow_private_endpoints
        self.max_response_bytes = int(max_response_bytes)
        self.round_deadline_s = float(round_deadline_s)
        self.max_timestamp_skew_s = float(max_timestamp_skew_s)
        self.dns_resolver = dns_resolver

    def _prepare_challenge(self, challenge: FireChallenge) -> FireChallenge:
        if self.validator_keypair is not None:
            from dataclasses import replace

            return replace(challenge, validator_hotkey=self.validator_keypair.ss58_address)
        return challenge

    def query_single_miner(
        self,
        endpoint: str,
        expected_uid: int,
        expected_hotkey: str,
        challenge: FireChallenge,
        client: httpx.Client | None = None,
        batch_start_monotonic: float | None = None,
    ) -> MinerForecast | None:
        """Send FireChallenge to one miner HTTP endpoint using IP-pinned DNS validation & sr25519 binding."""
        # Allow private endpoints automatically only when caller passes an in-memory TestClient
        is_test_client = client is not None and type(client).__name__ == "TestClient"
        pinned_sni: str | None = None
        host_header: str | None = None
        if is_test_client:
            if not validate_http_endpoint(endpoint, allow_private=True):
                return None
            url = endpoint.rstrip("/") + "/v1/forecast"
        else:
            pinned = resolve_and_pin_http_endpoint(
                endpoint,
                path="/v1/forecast",
                allow_private=self.allow_private_endpoints,
                resolver=self.dns_resolver,
            )
            if pinned is None:
                return None
            url, host_header, orig_host = pinned
            if url.startswith("https://"):
                pinned_sni = orig_host

        challenge = self._prepare_challenge(challenge)
        ch_hash = challenge.compute_challenge_hash()
        headers = {
            "Content-Type": "application/json",
            "X-FireSpread-Protocol": PROTOCOL_VERSION,
            "X-FireSpread-Challenge-Hash": ch_hash,
        }
        if host_header is not None:
            headers["Host"] = host_header
        if self.validator_keypair is not None:
            headers.update(
                sign_validator_request(
                    keypair=self.validator_keypair,
                    round_id=challenge.round_id,
                    challenge_hash=ch_hash,
                    target_uid=expected_uid,
                    target_hotkey=expected_hotkey,
                )
            )

        body = challenge.to_dict()
        req_extensions = {"sni_hostname": pinned_sni.encode("ascii")} if pinned_sni else None
        sent_utc = datetime.now(timezone.utc)
        t0 = time.perf_counter()
        ref_start = batch_start_monotonic if batch_start_monotonic is not None else t0
        try:
            if client is not None:
                if is_test_client:
                    resp = client.post(url, json=body, headers=headers)
                    if resp.status_code != 200 or len(resp.content) > self.max_response_bytes:
                        return None
                    data = resp.json()
                else:
                    with client.stream(
                        "POST",
                        url,
                        json=body,
                        headers=headers,
                        follow_redirects=False,
                        timeout=self.timeout_s,
                        extensions=req_extensions,
                    ) as resp:
                        if resp.status_code != 200:
                            return None
                        data = _read_bounded_json(resp, self.max_response_bytes)
            else:
                with httpx.Client(timeout=self.timeout_s, follow_redirects=False) as tmp_client:
                    with tmp_client.stream(
                        "POST",
                        url,
                        json=body,
                        headers=headers,
                        follow_redirects=False,
                        extensions=req_extensions,
                    ) as resp:
                        if resp.status_code != 200:
                            return None
                        data = _read_bounded_json(resp, self.max_response_bytes)
            now_mono = time.perf_counter()
            latency_ms = (now_mono - t0) * 1000.0
            arrival_ms = (now_mono - ref_start) * 1000.0
            received_utc = datetime.now(timezone.utc)
            if data is None or latency_ms > LATENCY_HARD_MS:
                return None
        except Exception:
            return None

        return self._parse_and_verify(
            data=data,
            expected_uid=expected_uid,
            expected_hotkey=expected_hotkey,
            challenge=challenge,
            latency_ms=latency_ms,
            arrival_ms=arrival_ms,
            sent_utc=sent_utc,
            received_utc=received_utc,
        )

    def _parse_and_verify(
        self,
        data: dict[str, Any],
        expected_uid: int,
        expected_hotkey: str,
        challenge: FireChallenge,
        latency_ms: float,
        arrival_ms: float | None = None,
        sent_utc: datetime | None = None,
        received_utc: datetime | None = None,
    ) -> MinerForecast | None:
        if latency_ms > LATENCY_HARD_MS or not math.isfinite(latency_ms) or latency_ms < 0.0:
            return None
        try:
            resp_uid = int(data["uid"])
            resp_hk = str(data["hotkey"])
            resp_round = str(data["round_id"])
            submitted_at = str(data["submitted_at_utc"])
            claimed_hash = str(data["commitment_hash"])
            sig_hex = str(data.get("signature", ""))
            resp_ch_hash = str(data.get("challenge_hash", ""))
            prob_grid = validate_prob_grid(data["prob_grid"], expected_size=challenge.grid_size)
        except Exception:
            return None

        expected_ch_hash = challenge.compute_challenge_hash()
        if resp_uid != expected_uid or resp_hk != expected_hotkey or resp_round != challenge.round_id:
            return None
        if resp_ch_hash != expected_ch_hash:
            return None

        # Strictly validate submitted_at_utc freshness against validator's own clock (A4 + B-04)
        sub_dt = _parse_iso_utc(submitted_at)
        if sub_dt is None:
            return None
        now_ref = received_utc or datetime.now(timezone.utc)
        low_ref = sent_utc or now_ref
        if (sub_dt - now_ref).total_seconds() > self.max_timestamp_skew_s:
            return None
        if (low_ref - sub_dt).total_seconds() > self.max_timestamp_skew_s:
            return None

        fc = MinerForecast(
            uid=resp_uid,
            hotkey=resp_hk,
            miner_name=_sanitize_label(data.get("miner_name"), f"Miner-{resp_uid}"),
            model_family=_sanitize_label(data.get("model_family"), "External Bittensor Miner"),
            round_id=resp_round,
            prob_grid=prob_grid,
            latency_ms=round(latency_ms, 2),
            submitted_at_utc=submitted_at,
            commitment_hash="",
            source="remote",
            arrival_ms=round(arrival_ms if arrival_ms is not None else latency_ms, 2),
            signature=sig_hex,
            challenge_hash=expected_ch_hash,
            received_at_utc=now_ref.isoformat(),
        )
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
                challenge_hash=expected_ch_hash,
                netuid=challenge.netuid,
                validator_hotkey=challenge.validator_hotkey,
                nonce=challenge.nonce,
                deadline_utc=challenge.deadline_utc,
            )
            if not ok:
                return None
        return fc

    def query_miners(
        self,
        targets: list[tuple[int, str, str]],
        challenge: FireChallenge,
    ) -> dict[int, MinerForecast]:
        """Fan out FireChallenge concurrently using shared monotonic arrival clock & total round deadline."""
        if not targets:
            return {}
        challenge = self._prepare_challenge(challenge)
        results: dict[int, MinerForecast] = {}
        # Scale worker pool to target count (up to 64) to avoid artificial pool-queue timing inversions (A4)
        workers = min(64, max(1, len(targets)))
        batch_start = time.perf_counter()

        with httpx.Client(timeout=self.timeout_s) as shared_client:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {
                    pool.submit(
                        self.query_single_miner,
                        endpoint,
                        uid,
                        hotkey,
                        challenge,
                        shared_client,
                        batch_start,
                    ): uid
                    for uid, hotkey, endpoint in targets
                }
                try:
                    for fut in as_completed(fut_map, timeout=self.round_deadline_s):
                        uid = fut_map[fut]
                        try:
                            fc = fut.result()
                            if fc is not None:
                                results[uid] = fc
                        except Exception:
                            continue
                except TimeoutError:
                    pass
        return results
