"""Testnet-only weight submission helpers: hotkey secret loading, temp wallets, and policy.

The GitHub Actions path loads only the validator hotkey into a restrictive temporary
wallet directory. The coldkey is never required. Secret values are never logged.
"""

from __future__ import annotations

import atexit
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bittensor.wallet import Keypair, Wallet

WEIGHT_HOTKEY_SECRET_ENV = "FIRESPREAD_TESTNET_VALIDATOR_HOTKEY"
EXPECTED_TESTNET_NETWORKS = frozenset({"test", "testnet"})
EXPECTED_TESTNET_NETUID = 781
EXPECTED_TESTNET_VALIDATOR_HOTKEY = "5H6NXwsc9bQ7V5cmQH56ckxwkAnVd9vNNJ7RCYEx6782x2u9"
EXPECTED_TESTNET_VALIDATOR_UID = 0
DEFAULT_ACTIVITY_CUTOFF_BLOCKS = 5000
DEFAULT_WEIGHTS_RATE_LIMIT_BLOCKS = 100
# Stay well inside the 5000-block inactivity window even if several 2-hour cron runs are dropped.
DEFAULT_KEEPALIVE_BLOCKS = 1500
TEMP_WALLET_NAME = "firespread_ci_weights"
TEMP_HOTKEY_NAME = "validator"


class WeightSubmissionConfigError(RuntimeError):
    """Raised when weight submission is requested but the runtime is not allowed to submit."""


@dataclass
class TemporaryHotkeyWallet:
    wallet: Wallet
    directory: Path
    ss58_address: str
    wallet_name: str = TEMP_WALLET_NAME
    hotkey_name: str = TEMP_HOTKEY_NAME

    def cleanup(self) -> None:
        cleanup_wallet_directory(self.directory)


def is_testnet_network(network: str | None) -> bool:
    return str(network or "").strip().lower() in EXPECTED_TESTNET_NETWORKS


def secret_is_configured(environ: dict[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return bool(str(env.get(WEIGHT_HOTKEY_SECRET_ENV, "")).strip())


def _looks_like_hex_seed(value: str) -> bool:
    raw = value[2:] if value.lower().startswith("0x") else value
    if len(raw) not in {64, 128}:
        return False
    try:
        bytes.fromhex(raw)
    except ValueError:
        return False
    return True


def keypair_from_hotkey_secret(secret: str) -> Keypair:
    """Parse a hotkey mnemonic, //URI, or hex seed. Never include the secret in errors."""
    value = str(secret or "").strip()
    if not value:
        raise WeightSubmissionConfigError(f"{WEIGHT_HOTKEY_SECRET_ENV} is empty")
    try:
        if value.startswith("//"):
            raise WeightSubmissionConfigError(
                f"{WEIGHT_HOTKEY_SECRET_ENV} must be the validator hotkey mnemonic or hex seed, not a //URI"
            )
        if _looks_like_hex_seed(value):
            seed = bytes.fromhex(value[2:] if value.lower().startswith("0x") else value)
            return Keypair.create_from_seed(seed)
        return Keypair.create_from_mnemonic(value)
    except WeightSubmissionConfigError:
        raise
    except Exception as exc:
        raise WeightSubmissionConfigError(
            f"{WEIGHT_HOTKEY_SECRET_ENV} could not be parsed as a hotkey mnemonic, URI, or seed "
            f"({type(exc).__name__})"
        ) from None


def _restrict_permissions(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        os.chmod(path, stat.S_IRWXU)
        for child in path.rglob("*"):
            if child.is_dir():
                os.chmod(child, stat.S_IRWXU)
            else:
                os.chmod(child, stat.S_IRUSR | stat.S_IWUSR)
    else:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


def cleanup_wallet_directory(path: Path | str | None) -> None:
    if not path:
        return
    target = Path(path)
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)


def load_temporary_hotkey_wallet(
    secret: str | None = None,
    expected_ss58: str = EXPECTED_TESTNET_VALIDATOR_HOTKEY,
    parent_dir: str | Path | None = None,
) -> TemporaryHotkeyWallet:
    """Create a hotkey-only wallet in a 0700 temporary directory.

    The directory is registered for process-exit cleanup. Callers must still
    delete it in a `finally` block after submission.
    """
    raw_secret = secret if secret is not None else os.getenv(WEIGHT_HOTKEY_SECRET_ENV, "")
    keypair = keypair_from_hotkey_secret(raw_secret)
    loaded_ss58 = str(keypair.ss58_address)
    if expected_ss58 and loaded_ss58 != expected_ss58:
        raise WeightSubmissionConfigError(
            "Loaded weight-submission hotkey does not match the registered validator hotkey "
            f"(loaded={loaded_ss58}, expected={expected_ss58})"
        )

    parent = Path(parent_dir) if parent_dir else Path(os.getenv("RUNNER_TEMP") or tempfile.gettempdir())
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="firespread-weight-wallet-", dir=str(parent)))
    os.chmod(directory, stat.S_IRWXU)
    atexit.register(cleanup_wallet_directory, directory)

    mnemonic = None
    seed_hex = None
    # Recreate from the already-parsed keypair without writing the original secret to logs.
    # Prefer seed when the Keypair object exposes it; otherwise regenerate from the input secret
    # using the same parser path that already succeeded.
    try:
        wallet = Wallet(name=TEMP_WALLET_NAME, hotkey=TEMP_HOTKEY_NAME, path=str(directory))
        value = str(raw_secret).strip()
        if _looks_like_hex_seed(value):
            seed_hex = value[2:] if value.lower().startswith("0x") else value
            wallet.regenerate_hotkey(seed=seed_hex, overwrite=True, suppress=True, use_password=False)
        else:
            mnemonic = value
            wallet.regenerate_hotkey(mnemonic=mnemonic, overwrite=True, suppress=True, use_password=False)
        _restrict_permissions(directory)
        wallet_ss58 = str(wallet.hotkey.ss58_address)
        if wallet_ss58 != loaded_ss58:
            cleanup_wallet_directory(directory)
            raise WeightSubmissionConfigError("Temporary wallet hotkey does not match the parsed secret")
        if expected_ss58 and wallet_ss58 != expected_ss58:
            cleanup_wallet_directory(directory)
            raise WeightSubmissionConfigError(
                "Temporary wallet hotkey does not match the registered validator hotkey"
            )
        coldkey_path = directory / TEMP_WALLET_NAME / "coldkey"
        if coldkey_path.exists():
            cleanup_wallet_directory(directory)
            raise WeightSubmissionConfigError("Temporary weight wallet unexpectedly created a coldkey file")
        return TemporaryHotkeyWallet(wallet=wallet, directory=directory, ss58_address=wallet_ss58)
    except Exception:
        cleanup_wallet_directory(directory)
        raise
    finally:
        mnemonic = None
        seed_hex = None
        raw_secret = None


def assert_testnet_submission_allowed(network: str | None, netuid: int | None) -> None:
    if not is_testnet_network(network):
        raise WeightSubmissionConfigError(
            f"Refusing to submit weights on network={network!r}; only Bittensor testnet is allowed"
        )
    if netuid is None or int(netuid) != EXPECTED_TESTNET_NETUID:
        raise WeightSubmissionConfigError(
            f"Refusing to submit weights on netuid={netuid!r}; only testnet NetUID {EXPECTED_TESTNET_NETUID} is allowed"
        )


def weights_changed(
    previous_uids: list[int] | None,
    previous_weights: list[float] | None,
    next_uids: list[int],
    next_weights: list[float],
    atol: float = 1e-6,
) -> bool:
    if not previous_uids or previous_weights is None:
        return True
    prev = {int(u): float(w) for u, w in zip(previous_uids, previous_weights)}
    nxt = {int(u): float(w) for u, w in zip(next_uids, next_weights)}
    if set(prev) != set(nxt):
        return True
    return any(abs(prev[u] - nxt[u]) > atol for u in nxt)


def should_submit_weights(
    *,
    weights_changed_since_last: bool,
    last_success: bool | None,
    blocks_since_last_update: int | None,
    rate_limit_blocks: int = DEFAULT_WEIGHTS_RATE_LIMIT_BLOCKS,
    keepalive_blocks: int = DEFAULT_KEEPALIVE_BLOCKS,
    activity_cutoff_blocks: int = DEFAULT_ACTIVITY_CUTOFF_BLOCKS,
) -> tuple[bool, str]:
    """Decide whether this cycle should submit weights.

    Returns `(should_submit, reason)`. Rate-limit skips are not failures.
    """
    rate_limit = max(0, int(rate_limit_blocks or 0))
    keepalive = max(rate_limit, int(keepalive_blocks or DEFAULT_KEEPALIVE_BLOCKS))
    cutoff = max(keepalive, int(activity_cutoff_blocks or DEFAULT_ACTIVITY_CUTOFF_BLOCKS))
    since = None if blocks_since_last_update is None else int(blocks_since_last_update)

    if since is not None and since < rate_limit:
        return False, f"rate_limited_wait_{rate_limit - since}_blocks"

    if last_success is False:
        return True, "retry_previous_failure"
    if weights_changed_since_last:
        return True, "weights_changed"
    if since is None:
        return True, "no_previous_on_chain_update"
    if since >= cutoff:
        return True, "validator_inactive_or_past_cutoff"
    if since >= keepalive:
        return True, "keepalive"
    return False, "unchanged_within_keepalive"


def public_weight_map(uids: list[int], weights: list[float]) -> dict[str, float]:
    return {str(int(u)): round(float(w), 8) for u, w in zip(uids, weights)}


def resolve_expected_validator_hotkey(deploy_info: dict[str, Any] | None = None) -> str:
    env_expected = os.getenv("FIRESPREAD_EXPECTED_VALIDATOR_HOTKEY", "").strip()
    if env_expected:
        return env_expected
    validator = (deploy_info or {}).get("validator") if isinstance(deploy_info, dict) else None
    if isinstance(validator, dict) and str(validator.get("hotkey") or "").strip():
        return str(validator["hotkey"]).strip()
    return EXPECTED_TESTNET_VALIDATOR_HOTKEY
