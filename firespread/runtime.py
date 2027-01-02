"""Runtime helpers for validator signing keys, .env parsing, and state-file recovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from bittensor.wallet import Keypair


class CorruptValidatorStateError(ValueError):
    """Raised when a persisted validator_state.json file cannot be parsed as an object."""


def strip_env_value(raw: str) -> str:
    """Strip whitespace and a single matching pair of surrounding quotes from a .env value."""
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def load_dotenv_file(path: Path, environ: dict[str, str] | None = None) -> None:
    """Load KEY=VALUE pairs from a local .env file without overriding existing variables."""
    target = os.environ if environ is None else environ
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, raw_val = stripped.split("=", 1)
        key = key.strip()
        value = strip_env_value(raw_val)
        if key and value:
            target.setdefault(key, value)


def load_request_signing_keypair(chain_client: Any | None = None) -> tuple[Keypair | None, str]:
    """Load the sr25519 key used to sign miner HTTP requests.

    Preference order:
    1. Dedicated request-signing secret (`FIRESPREAD_VALIDATOR_SIGNING_MNEMONIC`,
       `FIRESPREAD_VALIDATOR_SIGNING_URI`, or `FIRESPREAD_VALIDATOR_SIGNING_SEED`).
       This key is independent of the weight-submitting wallet hotkey and is the
       intended CI path.
    2. Local Bittensor wallet hotkey, when a wallet is present on the host.

    Returns `(keypair_or_none, source_label)`. Never logs secret material.
    """
    mnemonic = os.getenv("FIRESPREAD_VALIDATOR_SIGNING_MNEMONIC", "").strip()
    uri = os.getenv("FIRESPREAD_VALIDATOR_SIGNING_URI", "").strip()
    seed_hex = os.getenv("FIRESPREAD_VALIDATOR_SIGNING_SEED", "").strip()
    try:
        if mnemonic:
            return Keypair.create_from_mnemonic(mnemonic), "dedicated_mnemonic"
        if uri:
            return Keypair.create_from_uri(uri), "dedicated_uri"
        if seed_hex:
            seed = bytes.fromhex(seed_hex.removeprefix("0x"))
            return Keypair.create_from_seed(seed), "dedicated_seed"
    except Exception:
        return None, "dedicated_key_invalid"

    if chain_client is not None:
        try:
            return chain_client.wallet().hotkey, "wallet_hotkey"
        except Exception:
            return None, "wallet_unavailable"
    return None, "unsigned"


def inspect_state_file(path: Path) -> str:
    """Return `missing`, `ok`, or `corrupt` for a validator state JSON file."""
    if not path.exists():
        return "missing"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return "corrupt"
    return "ok" if isinstance(raw, dict) else "corrupt"


GENUINE_MISSING_BACKUP_REASONS = {
    "no_remote_backup_for_epoch",
    "table_not_created_run_schema_sql",
    "supabase_not_configured",
}


def prepare_validator_state(
    storage: Any,
    state_path: Path,
    epoch: str = "v3",
) -> dict[str, Any]:
    """Ensure a usable local state file exists before the validator starts.

    - Valid local file: keep it.
    - Missing or corrupt local file: restore from the configured Supabase backup.
    - Transient restore failure while Supabase is configured: abort.
    - Corrupt local file with no recoverable backup: abort (never start empty).
    - Missing local file and genuinely no remote backup: start empty (first run).
    """
    status = inspect_state_file(state_path)
    if status == "ok":
        return {"ready": True, "source": "local", "status": status}

    supabase_configured = bool(getattr(storage, "supabase_url", "") and getattr(storage, "supabase_key", ""))
    restore_res = storage.restore_validator_state(
        state_path,
        epoch=epoch,
        overwrite_existing=(status == "corrupt"),
    )
    if restore_res.get("restored"):
        restored_status = inspect_state_file(state_path)
        if restored_status != "ok":
            return {
                "ready": False,
                "source": "restore_corrupt",
                "status": restored_status,
                "restore": restore_res,
                "reason": "restored backup is not valid JSON object state",
            }
        return {"ready": True, "source": "supabase_backup", "status": status, "restore": restore_res}

    reason = str(restore_res.get("reason") or "")
    genuine_missing = reason in GENUINE_MISSING_BACKUP_REASONS
    if status == "corrupt":
        return {
            "ready": False,
            "source": "corrupt_unrecovered",
            "status": status,
            "restore": restore_res,
            "reason": f"local validator state is corrupt and backup restore failed ({reason or 'unknown'})",
        }
    if supabase_configured and not genuine_missing:
        return {
            "ready": False,
            "source": "restore_failed",
            "status": status,
            "restore": restore_res,
            "reason": f"Supabase state restore failed ({reason or 'unknown'}); refusing to start empty and overwrite the remote backup",
        }
    return {"ready": True, "source": "empty_first_run", "status": status, "restore": restore_res}
