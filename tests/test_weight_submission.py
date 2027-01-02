"""Automatic testnet weight submission, owner-UID fallback, and secret handling."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from bittensor.wallet import Wallet

from firespread.chain import BittensorChainClient, WeightSubmissionResult
from firespread.validator import FireSpreadValidator, build_default_miners
from firespread.weight_submit import (
    WEIGHT_HOTKEY_SECRET_ENV,
    WeightSubmissionConfigError,
    assert_testnet_submission_allowed,
    keypair_from_hotkey_secret,
    load_temporary_hotkey_wallet,
    should_submit_weights,
    weights_changed,
)


def _ephemeral_hotkey_secret(tmp_path: Path) -> tuple[str, str]:
    """Create a throwaway hotkey and return `(mnemonic, ss58)` without printing the secret."""
    wallet = Wallet(name="ephemeral_test", hotkey="validator", path=str(tmp_path / "src_wallet"))
    wallet.create_new_hotkey(use_password=False, overwrite=True, suppress=True)
    keyfile = tmp_path / "src_wallet" / "ephemeral_test" / "hotkeys" / "validator"
    payload = json.loads(keyfile.read_text(encoding="utf-8"))
    mnemonic = str(payload["secretPhrase"])
    ss58 = str(wallet.hotkey.ss58_address)
    payload = None
    return mnemonic, ss58


def test_hotkey_secret_parser_rejects_empty_and_uri():
    with pytest.raises(WeightSubmissionConfigError):
        keypair_from_hotkey_secret("")
    with pytest.raises(WeightSubmissionConfigError, match="mnemonic or hex seed"):
        keypair_from_hotkey_secret("//Alice")


def test_temporary_wallet_is_hotkey_only_restricted_and_deleted(tmp_path: Path):
    mnemonic, ss58 = _ephemeral_hotkey_secret(tmp_path)
    loaded = load_temporary_hotkey_wallet(
        secret=mnemonic,
        expected_ss58=ss58,
        parent_dir=tmp_path / "ci_parent",
    )
    try:
        assert loaded.ss58_address == ss58
        assert loaded.directory.exists()
        assert stat.S_IMODE(loaded.directory.stat().st_mode) == 0o700
        hotkey_file = loaded.directory / loaded.wallet_name / "hotkeys" / loaded.hotkey_name
        assert hotkey_file.exists()
        assert stat.S_IMODE(hotkey_file.stat().st_mode) == 0o600
        assert not (loaded.directory / loaded.wallet_name / "coldkey").exists()
    finally:
        loaded.cleanup()
    assert not loaded.directory.exists()


def test_temporary_wallet_rejects_mismatched_hotkey(tmp_path: Path):
    mnemonic, _ss58 = _ephemeral_hotkey_secret(tmp_path)
    with pytest.raises(WeightSubmissionConfigError, match="does not match"):
        load_temporary_hotkey_wallet(
            secret=mnemonic,
            expected_ss58="5H6NXwsc9bQ7V5cmQH56ckxwkAnVd9vNNJ7RCYEx6782x2u9",
            parent_dir=tmp_path / "ci_parent",
        )
    leftovers = list((tmp_path / "ci_parent").glob("firespread-weight-wallet-*")) if (tmp_path / "ci_parent").exists() else []
    assert leftovers == []


def test_submit_policy_respects_rate_limit_change_and_keepalive():
    submit, reason = should_submit_weights(
        weights_changed_since_last=True,
        last_success=True,
        blocks_since_last_update=40,
        rate_limit_blocks=100,
    )
    assert submit is False
    assert reason.startswith("rate_limited")

    submit, reason = should_submit_weights(
        weights_changed_since_last=True,
        last_success=True,
        blocks_since_last_update=150,
        rate_limit_blocks=100,
    )
    assert submit is True
    assert reason == "weights_changed"

    submit, reason = should_submit_weights(
        weights_changed_since_last=False,
        last_success=True,
        blocks_since_last_update=200,
        rate_limit_blocks=100,
        keepalive_blocks=1500,
    )
    assert submit is False
    assert reason == "unchanged_within_keepalive"

    submit, reason = should_submit_weights(
        weights_changed_since_last=False,
        last_success=True,
        blocks_since_last_update=1600,
        rate_limit_blocks=100,
        keepalive_blocks=1500,
        activity_cutoff_blocks=5000,
    )
    assert submit is True
    assert reason == "keepalive"

    submit, reason = should_submit_weights(
        weights_changed_since_last=False,
        last_success=False,
        blocks_since_last_update=200,
        rate_limit_blocks=100,
    )
    assert submit is True
    assert reason == "retry_previous_failure"


def test_weights_changed_detects_fallback_switch():
    assert weights_changed([1, 2], [0.4, 0.6], [1, 2], [0.4, 0.6]) is False
    assert weights_changed([1, 2], [0.4, 0.6], [0], [1.0]) is True


def test_refuse_non_testnet_submission():
    with pytest.raises(WeightSubmissionConfigError, match="only Bittensor testnet"):
        assert_testnet_submission_allowed("finney", 781)
    with pytest.raises(WeightSubmissionConfigError, match="NetUID 781"):
        assert_testnet_submission_allowed("test", 1)

    client = BittensorChainClient(network="finney", netuid=781)
    result = client.submit_weights(uids=[1], weights=[1.0])
    assert result.success is False
    assert result.mode == "refused"


def test_positive_miner_weights_are_submitted_without_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import firespread.validator as val_mod

    submitted: list[tuple[list[int], list[float]]] = []

    class _MockChain:
        network = "test"
        netuid = 781

        def current_block(self):
            return {"block": 9000000}

        def get_metagraph_summary(self):
            return [{"uid": u, "hotkey": f"hk_{u}"} for u in (0, 1, 2)]

        def submit_weights(self, uids, weights, **kwargs):
            submitted.append((list(uids), list(weights)))
            return WeightSubmissionResult(
                success=True,
                mode="commit_weights",
                netuid=781,
                block=9000000,
                extrinsic_id="1-1",
                message="ok",
                uids=list(uids),
                weights=list(weights),
            )

    monkeypatch.setattr(val_mod, "fetch_firms_detections", lambda window="7d": [])
    monkeypatch.setattr(val_mod, "fetch_weather_batch", lambda coords, **kw: {})
    val = FireSpreadValidator(
        miners=[],
        chain_client=_MockChain(),  # type: ignore[arg-type]
        state_path=tmp_path / "state.json",
    )
    val.ema_scores = {1: 0.7, 2: 0.3}
    val.remote_hotkeys = {1: "hk_1", 2: "hk_2"}
    val.uid_hotkeys = {1: "hk_1", 2: "hk_2"}
    out = val.run_live_cycle(submit_on_chain=True, allow_historical_bootstrap=False)
    assert submitted == [([1, 2], [0.7, 0.3])]
    assert out["subnet_status"]["last_weights_fallback"] is False
    assert out["miner_leaderboard"][0]["normalized_weight"] > 0


def test_rate_limit_skips_without_failing_and_keeps_previous_tx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import firespread.validator as val_mod

    submitted: list[list[int]] = []

    class _MockChain:
        network = "test"
        netuid = 781

        def current_block(self):
            return {"block": 9000040}

        def get_metagraph_summary(self):
            return [{"uid": u, "hotkey": f"hk_{u}"} for u in (1, 2)]

        def get_weight_timing(self, uid=0):
            return {
                "blocks_since_last_update": 20,
                "weights_rate_limit": 100,
                "activity_cutoff": 5000,
            }

        def submit_weights(self, uids, weights, **kwargs):
            submitted.append(list(uids))
            raise AssertionError("rate-limited cycles must not submit")

    monkeypatch.setattr(val_mod, "fetch_firms_detections", lambda window="7d": [])
    monkeypatch.setattr(val_mod, "fetch_weather_batch", lambda coords, **kw: {})
    state_path = tmp_path / "state.json"
    val = FireSpreadValidator(
        miners=[],
        chain_client=_MockChain(),  # type: ignore[arg-type]
        state_path=state_path,
    )
    val.ema_scores = {1: 0.5, 2: 0.5}
    val.remote_hotkeys = {1: "hk_1", 2: "hk_2"}
    val.last_weight_submission = {
        "last_success": True,
        "last_success_tx": "8999900-1",
        "last_success_mode": "commit_weights",
        "last_success_block": 8999900,
        "last_success_uids": [1, 2],
        "last_success_weights_list": [0.5, 0.5],
        "last_success_fallback": False,
    }
    out = val.run_live_cycle(submit_on_chain=True, allow_historical_bootstrap=False)
    assert submitted == []
    assert out["subnet_status"]["last_weights_success"] is None
    assert str(out["subnet_status"]["weights_submission_skipped_reason"]).startswith("rate_limited")
    assert out["subnet_status"]["last_weights_tx"] == "8999900-1"


def test_failed_submission_is_recorded_and_retried_next_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import firespread.validator as val_mod

    attempts = {"n": 0}

    class _MockChain:
        network = "test"
        netuid = 781

        def current_block(self):
            return {"block": 9002000}

        def get_metagraph_summary(self):
            return [{"uid": 1, "hotkey": "hk_1"}]

        def get_weight_timing(self, uid=0):
            return {"blocks_since_last_update": 400, "weights_rate_limit": 100, "activity_cutoff": 5000}

        def submit_weights(self, uids, weights, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return WeightSubmissionResult(
                    success=False,
                    mode="commit_weights",
                    netuid=781,
                    block=9002000,
                    extrinsic_id=None,
                    message="temporary rpc failure",
                    uids=list(uids),
                    weights=list(weights),
                )
            return WeightSubmissionResult(
                success=True,
                mode="commit_weights",
                netuid=781,
                block=9002000,
                extrinsic_id="9002000-2",
                message="ok",
                uids=list(uids),
                weights=list(weights),
            )

    monkeypatch.setattr(val_mod, "fetch_firms_detections", lambda window="7d": [])
    monkeypatch.setattr(val_mod, "fetch_weather_batch", lambda coords, **kw: {})
    state_path = tmp_path / "state.json"
    val = FireSpreadValidator(
        miners=[],
        chain_client=_MockChain(),  # type: ignore[arg-type]
        state_path=state_path,
    )
    val.ema_scores = {1: 1.0}
    val.remote_hotkeys = {1: "hk_1"}
    first = val.run_live_cycle(submit_on_chain=True, allow_historical_bootstrap=False)
    assert first["subnet_status"]["last_weights_success"] is False
    assert "temporary rpc failure" in str(first["subnet_status"]["last_weights_error"])

    val2 = FireSpreadValidator(
        miners=[],
        chain_client=_MockChain(),  # type: ignore[arg-type]
        state_path=state_path,
    )
    second = val2.run_live_cycle(submit_on_chain=True, allow_historical_bootstrap=False)
    assert attempts["n"] == 2
    assert second["subnet_status"]["last_weights_success"] is True
    assert second["subnet_status"]["last_weights_tx"] == "9002000-2"


def test_verify_validator_hotkey_mismatch_blocks_submit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import firespread.validator as val_mod

    submitted = []

    class _MockChain:
        network = "test"
        netuid = 781

        def current_block(self):
            return {"block": 9000000}

        def get_metagraph_summary(self):
            return [{"uid": 1, "hotkey": "hk_1"}]

        def verify_validator_hotkey(self, expected_ss58, uid=0):
            raise RuntimeError("Loaded hotkey does not match registered validator hotkey")

        def submit_weights(self, uids, weights, **kwargs):
            submitted.append(list(uids))
            raise AssertionError("must not submit with a mismatched hotkey")

    monkeypatch.setattr(val_mod, "fetch_firms_detections", lambda window="7d": [])
    monkeypatch.setattr(val_mod, "fetch_weather_batch", lambda coords, **kw: {})
    val = FireSpreadValidator(
        miners=[],
        chain_client=_MockChain(),  # type: ignore[arg-type]
        state_path=tmp_path / "state.json",
    )
    val.ema_scores = {1: 1.0}
    val.remote_hotkeys = {1: "hk_1"}
    out = val.run_live_cycle(submit_on_chain=True, allow_historical_bootstrap=False)
    assert submitted == []
    assert out["subnet_status"]["last_weights_success"] is False
    assert "does not match" in str(out["subnet_status"]["last_weights_error"])


def test_weight_secret_env_name_is_distinct_from_request_signing_secret():
    assert WEIGHT_HOTKEY_SECRET_ENV == "FIRESPREAD_TESTNET_VALIDATOR_HOTKEY"
    assert WEIGHT_HOTKEY_SECRET_ENV != "FIRESPREAD_VALIDATOR_SIGNING_MNEMONIC"
    workflow = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "sync-live-fires.yml"
    text = workflow.read_text(encoding="utf-8")
    assert "FIRESPREAD_VALIDATOR_SIGNING_MNEMONIC" in text
    assert WEIGHT_HOTKEY_SECRET_ENV in text
    assert "pull_request" not in text
