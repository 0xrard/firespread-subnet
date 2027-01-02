"""Regression tests for the post-review validator, CI, Docker, and hygiene fixes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from bittensor.wallet import Keypair

from firespread.chain import BittensorChainClient, WeightSubmissionResult
from firespread.receipt_store import ValidatorReceiptStore
from firespread.runtime import (
    CorruptValidatorStateError,
    inspect_state_file,
    load_dotenv_file,
    load_request_signing_keypair,
    prepare_validator_state,
    strip_env_value,
)
from firespread.storage import FireSpreadStorage
from firespread.validator import FireSpreadValidator, build_default_miners


def test_dotenv_parser_strips_surrounding_quotes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        'SUPABASE_URL="https://example.supabase.co"\n'
        "BITTENSOR_WALLET_NAME='quoted_wallet'\n"
        "UNQUOTED=plain\n",
        encoding="utf-8",
    )
    target: dict[str, str] = {}
    load_dotenv_file(env_file, environ=target)
    assert target["SUPABASE_URL"] == "https://example.supabase.co"
    assert target["BITTENSOR_WALLET_NAME"] == "quoted_wallet"
    assert target["UNQUOTED"] == "plain"
    assert strip_env_value('"abc"') == "abc"


def test_dedicated_signing_uri_loads_without_wallet(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FIRESPREAD_VALIDATOR_SIGNING_URI", "//FireSpreadCI/RequestSigner")
    monkeypatch.delenv("FIRESPREAD_VALIDATOR_SIGNING_MNEMONIC", raising=False)
    monkeypatch.delenv("FIRESPREAD_VALIDATOR_SIGNING_SEED", raising=False)
    kp, source = load_request_signing_keypair(chain_client=None)
    assert source == "dedicated_uri"
    assert kp is not None
    assert kp.ss58_address == Keypair.create_from_uri("//FireSpreadCI/RequestSigner").ss58_address


def test_corrupt_state_file_raises_instead_of_starting_empty(tmp_path: Path):
    state_file = tmp_path / "validator_state.json"
    state_file.write_text("{not-json", encoding="utf-8")
    with pytest.raises(CorruptValidatorStateError):
        ValidatorReceiptStore(state_path=state_file)


def test_prepare_state_aborts_on_transient_supabase_restore_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import firespread.storage as st_mod

    class _Resp:
        status_code = 503
        is_success = False
        text = "unavailable"

        def json(self):
            return {}

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, params=None):
            return _Resp()

    monkeypatch.setattr(st_mod.httpx, "Client", _FakeClient)
    storage = FireSpreadStorage(supabase_url="https://example.supabase.co", supabase_key="service-test-key")
    missing = tmp_path / "missing_state.json"
    prep = prepare_validator_state(storage, missing, epoch="v3")
    assert prep["ready"] is False
    assert "refusing to start empty" in str(prep["reason"])

    corrupt = tmp_path / "corrupt_state.json"
    corrupt.write_text("{bad", encoding="utf-8")
    prep_corrupt = prepare_validator_state(storage, corrupt, epoch="v3")
    assert prep_corrupt["ready"] is False
    assert inspect_state_file(corrupt) == "corrupt"


def test_prepare_state_allows_first_run_when_backup_genuinely_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import firespread.storage as st_mod

    class _Resp:
        status_code = 200
        is_success = True
        text = "[]"

        def json(self):
            return []

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, params=None):
            return _Resp()

    monkeypatch.setattr(st_mod.httpx, "Client", _FakeClient)
    storage = FireSpreadStorage(supabase_url="https://example.supabase.co", supabase_key="service-test-key")
    prep = prepare_validator_state(storage, tmp_path / "fresh.json", epoch="v3")
    assert prep["ready"] is True
    assert prep["source"] == "empty_first_run"


def test_prepare_state_restores_corrupt_local_file_from_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import firespread.storage as st_mod

    backup = {"ema_scores": {"1": 0.2}, "pending_rounds": {}, "uid_hotkeys": {"1": "hk1"}}

    class _Resp:
        status_code = 200
        is_success = True
        text = "ok"

        def json(self):
            return [{"state": backup, "updated_at": "2026-12-31T00:00:00Z"}]

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, params=None):
            return _Resp()

    monkeypatch.setattr(st_mod.httpx, "Client", _FakeClient)
    storage = FireSpreadStorage(supabase_url="https://example.supabase.co", supabase_key="service-test-key")
    state_file = tmp_path / "validator_state.json"
    state_file.write_text("{corrupt", encoding="utf-8")
    prep = prepare_validator_state(storage, state_file, epoch="v3")
    assert prep["ready"] is True
    assert json.loads(state_file.read_text(encoding="utf-8")) == backup


def test_mark_settled_can_defer_persist_until_scores_are_saved(tmp_path: Path):
    state_file = tmp_path / "state.json"
    store = ValidatorReceiptStore(state_path=state_file)
    store.ema_scores = {1: 0.4}
    store.mark_settled("LIVE-1", [1], {"voided": False}, persist=False)
    assert not state_file.exists()
    store.save()
    raw = json.loads(state_file.read_text(encoding="utf-8"))
    assert "LIVE-1" in raw["settled_rounds"]
    assert raw["ema_scores"]["1"] == 0.4


def test_hotkey_change_resets_uid_reputation_and_migrates_legacy_state(tmp_path: Path):
    state_file = tmp_path / "state.json"
    legacy = {
        "pending_rounds": {},
        "settled_rounds": {},
        "settled_receipt_keys": [],
        "settled_event_keys": [],
        "ema_scores": {"2": 0.55},
        "miner_round_counts": {"2": 6},
        "pooled_stats": {"2": {"brier_sum": 1.0, "brier_count": 6.0}},
    }
    state_file.write_text(json.dumps(legacy), encoding="utf-8")
    store = ValidatorReceiptStore(state_path=state_file)
    assert store.uid_hotkeys == {}
    assert store.bind_uid_hotkey(2, "hk_old") is False
    assert store.ema_scores[2] == 0.55
    store.save()

    store2 = ValidatorReceiptStore(state_path=state_file)
    assert store2.uid_hotkeys[2] == "hk_old"
    assert store2.bind_uid_hotkey(2, "hk_new") is True
    assert 2 not in store2.ema_scores
    assert 2 not in store2.miner_round_counts
    assert 2 not in store2.pooled_stats
    assert store2.uid_hotkeys[2] == "hk_new"


def test_discovery_hotkey_change_resets_reputation(tmp_path: Path):
    state_file = tmp_path / "state.json"
    val = FireSpreadValidator(miners=[], state_path=state_file)
    val.ema_scores[5] = 0.7
    val.miner_round_counts[5] = 8
    val.pooled_stats[5] = {"brier_sum": 1.2, "brier_count": 8.0}
    val._bind_uid_hotkey(5, "hk_original")
    val._sync_state_to_store()

    class _MockChain:
        network = "test"
        netuid = 781

        def get_metagraph_summary(self):
            return [{"uid": 5, "hotkey": "hk_reassigned", "axon_ip": "1.1.1.1", "axon_port": 8095}]

    val2 = FireSpreadValidator(
        miners=[],
        chain_client=_MockChain(),  # type: ignore[arg-type]
        state_path=state_file,
        discover_metagraph_miners=True,
    )
    assert val2.remote_hotkeys[5] == "hk_reassigned"
    assert val2.ema_scores.get(5, 0.0) == 0.0
    assert 5 not in val2.miner_round_counts


def test_validator_startup_survives_unreachable_chain_rpc(tmp_path: Path):
    class _BrokenChain:
        network = "test"
        netuid = 781

        def get_metagraph_summary(self):
            raise ConnectionError("rpc unreachable")

    val = FireSpreadValidator(
        miners=build_default_miners(),
        chain_client=_BrokenChain(),  # type: ignore[arg-type]
        state_path=tmp_path / "state.json",
        discover_metagraph_miners=True,
    )
    assert val.discovery_error is not None
    assert "rpc unreachable" in val.discovery_error
    assert val.remote_endpoints == {}


def test_submit_weights_exception_does_not_abort_cycle_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import firespread.validator as val_mod

    class _MockChain:
        network = "test"
        netuid = 781

        def current_block(self):
            return {"block": 9000000}

        def get_metagraph_summary(self):
            return [{"uid": u, "hotkey": f"hk_{u}"} for u in (1, 2, 3, 4)]

        def submit_weights(self, uids, weights, **kwargs):
            raise RuntimeError("chain submit exploded")

    monkeypatch.setattr(val_mod, "fetch_firms_detections", lambda window="7d": [])
    monkeypatch.setattr(val_mod, "fetch_weather_batch", lambda coords, **kw: {})
    val = FireSpreadValidator(
        miners=build_default_miners(),
        chain_client=_MockChain(),  # type: ignore[arg-type]
        state_path=tmp_path / "state.json",
    )
    val.ema_scores = {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1}
    val.remote_hotkeys = {1: "hk_1", 2: "hk_2", 3: "hk_3", 4: "hk_4"}
    out = val.run_live_cycle(submit_on_chain=True, allow_historical_bootstrap=False)
    assert out["subnet_status"]["last_weights_success"] is False
    assert "chain submit exploded" in str(out["subnet_status"]["last_weights_error"])
    assert "live_forecasts" in out
    assert "miner_leaderboard" in out


def test_weight_submission_skips_uid_whose_hotkey_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import firespread.validator as val_mod

    submitted: list[list[int]] = []

    class _MockChain:
        network = "test"
        netuid = 781

        def current_block(self):
            return {"block": 9000000}

        def get_metagraph_summary(self):
            return [
                {"uid": 1, "hotkey": "hk_1"},
                {"uid": 2, "hotkey": "hk_new_owner"},
            ]

        def submit_weights(self, uids, weights, **kwargs):
            submitted.append(list(uids))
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
    val.ema_scores = {1: 0.6, 2: 0.4}
    val.remote_hotkeys = {1: "hk_1", 2: "hk_old_owner"}
    val.uid_hotkeys = {1: "hk_1", 2: "hk_old_owner"}
    val.run_live_cycle(submit_on_chain=True, allow_historical_bootstrap=False)
    assert submitted == [[1]]


def test_commit_weights_falls_back_only_when_commit_reveal_disabled():
    client = BittensorChainClient(network="test", netuid=781)

    class _Sub:
        class subnets:
            @staticmethod
            def subnet_hyperparameters(netuid):
                return {"commit_reveal_weights_enabled": True}

    assert client._should_fallback_to_set_weights(_Sub(), 781, "NotEnoughStakeToSetWeights") is False
    assert client._should_fallback_to_set_weights(_Sub(), 781, "commit reveal is not enabled") is True

    class _Disabled:
        class subnets:
            @staticmethod
            def subnet_hyperparameters(netuid):
                return {"commit_reveal_weights_enabled": False}

    assert client._should_fallback_to_set_weights(_Disabled(), 781, "some other commit failure") is True


def test_register_script_reads_wallet_from_args_and_env(monkeypatch: pytest.MonkeyPatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "register_testnet_subnet",
        Path(__file__).resolve().parent.parent / "scripts" / "register_testnet_subnet.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("BITTENSOR_WALLET_NAME", "env_wallet")
    monkeypatch.setenv("BITTENSOR_VALIDATOR_HOTKEY", "env_hotkey")
    args = mod.parse_args([])
    assert args.wallet == "env_wallet"
    assert args.hotkey == "env_hotkey"
    assert args.max_attempts >= 1
    args2 = mod.parse_args(["--wallet", "cli_wallet", "--hotkey", "cli_hk", "--max-attempts", "3"])
    assert args2.wallet == "cli_wallet"
    assert args2.hotkey == "cli_hk"
    assert args2.max_attempts == 3


def test_docker_and_compose_defaults_do_not_submit_or_use_ephemeral_miner():
    root = Path(__file__).resolve().parent.parent
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    assert 'CMD ["python", "scripts/run_live_cycle.py"]' in dockerfile
    assert "run_live_cycle.py --submit" not in dockerfile
    assert "run_live_cycle.py --submit" not in compose
    assert "0.0.0.0" in compose
    assert "--ephemeral-key" not in compose
    assert "FIRESPREAD_ALLOWED_VALIDATORS" in compose
    assert "GitHub Actions" in compose


def test_ci_workflow_documents_optional_signing_secret_and_conditional_submit():
    workflow = (
        Path(__file__).resolve().parent.parent / ".github" / "workflows" / "sync-live-fires.yml"
    ).read_text(encoding="utf-8")
    assert "FIRESPREAD_VALIDATOR_SIGNING_MNEMONIC" in workflow
    assert "FIRESPREAD_TESTNET_VALIDATOR_HOTKEY" in workflow
    assert "github.event.repository.default_branch" in workflow
    assert "pull_request" not in workflow
    assert "--submit" in workflow
    assert "--fail-on-zero-remote-miners" in workflow
    assert "--no-discover-axons" in workflow
    # The weight hotkey secret must not be injected into earlier setup steps.
    setup_prefix = workflow.split("Run live Australia NASA FIRMS cycle")[0]
    assert "FIRESPREAD_TESTNET_VALIDATOR_HOTKEY" not in setup_prefix
