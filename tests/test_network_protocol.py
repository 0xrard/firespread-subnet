"""End-to-end cryptographic & HTTP network protocol tests for FireSpread Bittensor miners."""

from __future__ import annotations

import socket
import threading
import time

import httpx
import pytest
import uvicorn
from bittensor.wallet import Keypair
from fastapi.testclient import TestClient

from firespread.miner_server import create_miner_app
from firespread.miners import CalibratedSpatioMLMiner, LazyStaticMiner, WindSlopePhysicsMiner
from firespread.network import FireSpreadNetworkClient, validate_prob_grid
from firespread.scoring import settle_round
from firespread.validator import FireSpreadValidator
from tests.test_scoring import _make_synthetic_challenge_and_truth


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_signed_http_miner_roundtrip_and_settlement():
    ch, g1 = _make_synthetic_challenge_and_truth(seed=101)
    kp = Keypair.create_from_uri("//FireSpreadTest/Miner1")
    kp_val = Keypair.create_from_uri("//FireSpreadTest/Val1")
    miner = WindSlopePhysicsMiner(uid=2, hotkey=kp.ss58_address)
    app = create_miner_app(
        miner=miner,
        signing_keypair=kp,
        require_validator_sig=True,
        allowed_validators={kp_val.ss58_address},
    )

    client = FireSpreadNetworkClient(validator_keypair=kp_val, verify_signatures=True)
    with TestClient(app, base_url="http://miner.local") as http_client:
        fc = client.query_single_miner(
            endpoint="http://miner.local",
            expected_uid=2,
            expected_hotkey=kp.ss58_address,
            challenge=ch,
            client=http_client,
        )

    assert fc is not None
    assert fc.uid == 2
    assert fc.hotkey == kp.ss58_address
    assert fc.source == "remote"
    assert len(fc.commitment_hash) == 64
    assert fc.latency_ms >= 0.0

    settlement, updated = settle_round(ch, [fc], g1, "2026-12-25T18:00:00+00:00", {})
    assert not settlement.voided
    assert updated[2] > 0.0


def test_tampered_grid_rejected():
    ch, _ = _make_synthetic_challenge_and_truth(seed=102)
    kp = Keypair.create_from_uri("//FireSpreadTest/MinerTamper")
    miner = WindSlopePhysicsMiner(uid=2, hotkey=kp.ss58_address)
    app = create_miner_app(miner=miner, signing_keypair=kp, require_validator_sig=False)

    with TestClient(app, base_url="http://miner.local") as http_client:
        resp = http_client.post("/v1/forecast", json=ch.to_dict())
        assert resp.status_code == 200
        tampered = resp.json()

    tampered["prob_grid"][10][10] = 0.1234 if tampered["prob_grid"][10][10] != 0.1234 else 0.5678
    verifier = FireSpreadNetworkClient(verify_signatures=True)
    assert verifier._parse_and_verify(tampered, 2, kp.ss58_address, ch, latency_ms=12.0) is None


def test_spoofed_hotkey_signature_rejected():
    ch, _ = _make_synthetic_challenge_and_truth(seed=103)
    kp_real = Keypair.create_from_uri("//FireSpreadTest/RealMiner")
    kp_attacker = Keypair.create_from_uri("//FireSpreadTest/Attacker")
    miner = WindSlopePhysicsMiner(uid=2, hotkey=kp_attacker.ss58_address)
    app = create_miner_app(miner=miner, signing_keypair=kp_attacker, require_validator_sig=False)

    client = FireSpreadNetworkClient(verify_signatures=True)
    with TestClient(app, base_url="http://miner.local") as http_client:
        fc = client.query_single_miner(
            endpoint="http://miner.local",
            expected_uid=2,
            expected_hotkey=kp_real.ss58_address,
            challenge=ch,
            client=http_client,
        )
    assert fc is None


def test_invalid_probability_bounds_rejected():
    valid = [[0.25] * 21 for _ in range(21)]
    assert len(validate_prob_grid(valid, expected_size=21)) == 21

    bad_oob = [[0.25] * 21 for _ in range(21)]
    bad_oob[5][5] = 1.5
    with pytest.raises(ValueError):
        validate_prob_grid(bad_oob, expected_size=21)

    bad_nan = [[0.25] * 21 for _ in range(21)]
    bad_nan[3][3] = float("nan")
    with pytest.raises(ValueError):
        validate_prob_grid(bad_nan, expected_size=21)

    with pytest.raises(ValueError):
        validate_prob_grid([[0.5] * 10 for _ in range(10)], expected_size=21)


def test_validator_request_authentication_enforced():
    ch, _ = _make_synthetic_challenge_and_truth(seed=104)
    kp_miner = Keypair.create_from_uri("//FireSpreadTest/ProtectedMiner")
    kp_val = Keypair.create_from_uri("//FireSpreadTest/Validator")
    kp_stranger = Keypair.create_from_uri("//FireSpreadTest/Stranger")

    miner = WindSlopePhysicsMiner(uid=1, hotkey=kp_miner.ss58_address)
    app = create_miner_app(
        miner=miner,
        signing_keypair=kp_miner,
        require_validator_sig=True,
        allowed_validators={kp_val.ss58_address},
    )

    with TestClient(app, base_url="http://miner.local") as hc:
        unsigned_client = FireSpreadNetworkClient(validator_keypair=None, verify_signatures=True)
        assert unsigned_client.query_single_miner("http://miner.local", 1, kp_miner.ss58_address, ch, client=hc) is None

        stranger_client = FireSpreadNetworkClient(validator_keypair=kp_stranger, verify_signatures=True)
        assert stranger_client.query_single_miner("http://miner.local", 1, kp_miner.ss58_address, ch, client=hc) is None

        val_client = FireSpreadNetworkClient(validator_keypair=kp_val, verify_signatures=True)
        fc = val_client.query_single_miner("http://miner.local", 1, kp_miner.ss58_address, ch, client=hc)
    assert fc is not None
    assert fc.hotkey == kp_miner.ss58_address


def test_hybrid_validator_queries_live_localhost_miner():
    """Spin up a real TCP uvicorn HTTP miner server and query it via FireSpreadValidator._collect_forecasts."""
    ch, _ = _make_synthetic_challenge_and_truth(seed=105)
    kp_remote = Keypair.create_from_uri("//FireSpreadTest/LiveTcpMiner")
    kp_val = Keypair.create_from_uri("//FireSpreadTest/LiveTcpValidator")
    remote_miner = WindSlopePhysicsMiner(uid=2, hotkey=kp_remote.ss58_address, miner_name="LiveHTTP-Physics")
    app = create_miner_app(
        miner=remote_miner,
        signing_keypair=kp_remote,
        require_validator_sig=True,
        allowed_validators={kp_val.ss58_address},
    )

    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread_exc: list[BaseException] = []

    def _run_server() -> None:
        try:
            server.run()
        except BaseException as exc:
            thread_exc.append(exc)

    thread = threading.Thread(target=_run_server, daemon=True)
    thread.start()

    deadline = time.time() + 5.0
    ready = False
    last_err: Exception | None = None
    while time.time() < deadline:
        if thread_exc:
            raise RuntimeError(f"uvicorn server thread crashed: {thread_exc[0]!r}") from thread_exc[0]
        if server.started:
            try:
                r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception as exc:
                last_err = exc
        time.sleep(0.05)
    assert ready, f"Live uvicorn miner server failed to start (started={server.started}, last_err={last_err!r}, exc={thread_exc!r})"

    try:
        local_ml = CalibratedSpatioMLMiner(uid=1, hotkey="5LocalML")
        local_lazy = LazyStaticMiner(uid=4, hotkey="5LocalLazy")

        net_client = FireSpreadNetworkClient(
            validator_keypair=kp_val,
            verify_signatures=True,
            allow_private_endpoints=True,
        )
        val = FireSpreadValidator(
            miners=[local_ml, local_lazy],
            remote_endpoints={2: f"http://127.0.0.1:{port}"},
            remote_hotkeys={2: kp_remote.ss58_address},
            network_client=net_client,
            allow_private_endpoints=True,
        )
        fcs = val._collect_forecasts(ch)
        assert len(fcs) == 3
        assert val.remote_hits == 1
        assert val.remote_misses == 0
        live_fc = next(f for f in fcs if f.uid == 2)
        assert live_fc.miner_name == "LiveHTTP-Physics"
        assert live_fc.hotkey == kp_remote.ss58_address
        assert live_fc.source == "remote"
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


def test_verify_validator_request_requires_nonce_and_blocks_concurrent_replay():
    """Regression test: empty request_nonce rejected when seen_nonces is active; concurrent replays allow only 1 hit."""
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime, timezone
    from firespread.network import canonical_request_bytes, sign_validator_request, verify_validator_request

    kp_val = Keypair.create_from_uri("//FireSpread/Test/NonceVal")
    ts = datetime.now(timezone.utc).isoformat()
    seen: dict[str, float] = {}

    # 1. Valid cryptographic signature with empty nonce MUST be rejected when replay tracking is active
    msg_empty = canonical_request_bytes(
        round_id="R-NONCE",
        validator_hotkey=kp_val.ss58_address,
        timestamp_iso=ts,
        challenge_hash="ch1",
        target_uid=1,
        target_hotkey="5Miner",
        request_nonce="",
    )
    raw_sig = kp_val.sign(msg_empty)
    sig_empty = raw_sig.hex() if isinstance(raw_sig, (bytes, bytearray)) else str(raw_sig)
    # Without replay tracking the signature itself is valid, proving rejection below is strictly due to empty nonce
    assert verify_validator_request(
        round_id="R-NONCE",
        validator_hotkey=kp_val.ss58_address,
        timestamp_iso=ts,
        signature_hex=sig_empty,
        allowed_validators={kp_val.ss58_address},
        challenge_hash="ch1",
        target_uid=1,
        target_hotkey="5Miner",
        request_nonce="",
        seen_nonces=None,
    ) is True
    assert verify_validator_request(
        round_id="R-NONCE",
        validator_hotkey=kp_val.ss58_address,
        timestamp_iso=ts,
        signature_hex=sig_empty,
        allowed_validators={kp_val.ss58_address},
        challenge_hash="ch1",
        target_uid=1,
        target_hotkey="5Miner",
        request_nonce="",
        seen_nonces=seen,
    ) is False

    # 2. Concurrent requests carrying the same valid nonce MUST accept strictly 1 request (atomic lock)
    nonce = "unique-nonce-999"
    hdrs = sign_validator_request(
        kp_val, "R-NONCE", ts, challenge_hash="ch1", target_uid=1, target_hotkey="5Miner", request_nonce=nonce
    )
    sig_valid = hdrs["X-FireSpread-Signature"]

    def _call(_: int) -> bool:
        return verify_validator_request(
            round_id="R-NONCE",
            validator_hotkey=kp_val.ss58_address,
            timestamp_iso=ts,
            signature_hex=sig_valid,
            allowed_validators={kp_val.ss58_address},
            challenge_hash="ch1",
            target_uid=1,
            target_hotkey="5Miner",
            request_nonce=nonce,
            seen_nonces=seen,
        )

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_call, range(8)))
    assert sum(1 for r in results if r) == 1

