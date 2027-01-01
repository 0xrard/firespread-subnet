#!/usr/bin/env python3
"""Launch a standalone FireSpread Bittensor Miner HTTP node with sr25519 signing.

Examples:
  # 1. Local test without creating a wallet (uses ephemeral sr25519 keypair):
  python scripts/run_miner.py --model physics --port 8092 --ephemeral-key

  # 2. Testnet NetUID 781 miner using a real Bittensor wallet + on-chain Axon publish:
  python scripts/run_miner.py \
      --model ml \
      --wallet firespread_testnet --hotkey miner_ml \
      --network test --netuid 781 \
      --port 8091 --serve-axon --external-ip <YOUR_PUBLIC_IP>
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn
from bittensor.wallet import Keypair, Wallet

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from firespread.chain import BittensorChainClient
from firespread.miner_server import create_miner_app
from firespread.miners import (
    BaseFireMiner,
    CalibratedSpatioMLMiner,
    IsotropicDiffusionMiner,
    LazyStaticMiner,
    WindSlopePhysicsMiner,
)


def _build_miner(model: str, uid: int, hotkey: str, custom_name: str | None = None) -> BaseFireMiner:
    if model == "ml":
        return CalibratedSpatioMLMiner(uid=uid, hotkey=hotkey, miner_name=custom_name or "EmberML-WindSlope")
    if model == "physics":
        return WindSlopePhysicsMiner(uid=uid, hotkey=hotkey, miner_name=custom_name or "RothermelWind-CA")
    if model == "isotropic":
        return IsotropicDiffusionMiner(uid=uid, hotkey=hotkey, miner_name=custom_name or "IsotropicKernel-Base")
    if model == "lazy":
        return LazyStaticMiner(uid=uid, hotkey=hotkey, miner_name=custom_name or "LazyStatic-Adversary")
    raise ValueError(f"Unsupported model preset: {model}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a standalone signed FireSpread Bittensor Miner node")
    parser.add_argument("--model", choices=["ml", "physics", "isotropic", "lazy"], default="physics")
    parser.add_argument("--name", default=None, help="Optional display name for this miner")
    parser.add_argument("--wallet", default="firespread_testnet", help="Bittensor wallet name")
    parser.add_argument("--hotkey", default="miner_ml", help="Bittensor hotkey name")
    parser.add_argument("--network", default="test", help="Bittensor network (test | finney | local)")
    parser.add_argument("--netuid", type=int, default=781, help="Bittensor subnet NetUID (default: 781)")
    parser.add_argument("--uid", type=int, default=None, help="Override UID (auto-resolved from chain if omitted)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 only behind firewall/public axon)")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--serve-axon", action="store_true", help="Publish external IP/port on-chain via bt.ServeAxon")
    parser.add_argument("--external-ip", default=None, help="Public IPv4 advertised on-chain when --serve-axon is set")
    parser.add_argument("--ephemeral-key", action="store_true", help="Use a random temporary sr25519 keypair (local dev only)")
    parser.add_argument(
        "--dev-uri",
        default="",
        help="Optional deterministic development URI used only with --ephemeral-key (never for production)",
    )
    parser.add_argument(
        "--allow-unsigned-dev",
        action="store_true",
        help="Disable validator sr25519 signature verification (local dev/testing only; default enforces auth)",
    )
    parser.add_argument(
        "--allowed-validators",
        default=os.getenv("FIRESPREAD_ALLOWED_VALIDATORS", ""),
        help="Comma-separated ss58 validator hotkeys permitted to query this miner (auto-loaded from metagraph if omitted)",
    )
    args = parser.parse_args()

    wallet: Wallet | None = None
    allowed_validators: set[str] | None = None
    if args.allowed_validators.strip():
        allowed_validators = {h.strip() for h in args.allowed_validators.split(",") if h.strip()}

    if args.ephemeral_key:
        if args.dev_uri.strip():
            signing_kp = Keypair.create_from_uri(args.dev_uri.strip())
        else:
            signing_kp = Keypair.create_from_mnemonic(Keypair.generate_mnemonic())
        hotkey_ss58 = signing_kp.ss58_address
        uid = args.uid if args.uid is not None else 1
        print(f"[FireSpread Miner] Ephemeral dev sr25519 hotkey: {hotkey_ss58} (UID {uid})", flush=True)
        if not args.allow_unsigned_dev and not allowed_validators:
            print(
                "[FireSpread Miner] Fail-closed auth active: pass --allowed-validators <SS58> "
                "or --allow-unsigned-dev to accept local dev queries.",
                flush=True,
            )
    else:
        wallet = Wallet(name=args.wallet, hotkey=args.hotkey)
        signing_kp = wallet.hotkey
        hotkey_ss58 = signing_kp.ss58_address
        uid = args.uid
        client = BittensorChainClient(
            network=args.network,
            netuid=args.netuid,
            wallet_name=args.wallet,
            hotkey_name=args.hotkey,
        )
        if uid is None:
            try:
                sub = client.connect()
                on_chain_uid = sub.neurons.uid(hotkey_ss58=hotkey_ss58, netuid=args.netuid)
                uid = int(on_chain_uid) if on_chain_uid is not None else 1
            except Exception as exc:
                print(f"[FireSpread Miner] Warning: could not resolve on-chain UID ({exc}); defaulting to 1", flush=True)
                uid = 1
        if allowed_validators is None and not args.allow_unsigned_dev:
            try:
                allowed_validators = client.discover_validator_hotkeys(netuid=args.netuid)
                print(
                    f"[FireSpread Miner] Loaded {len(allowed_validators)} permitted validator hotkey(s) from metagraph",
                    flush=True,
                )
            except Exception as exc:
                allowed_validators = set()
                print(
                    f"[FireSpread Miner] Warning: could not load validator allowlist ({exc}); "
                    "running fail-closed (all requests will return 401 until configured).",
                    flush=True,
                )
        print(
            f"[FireSpread Miner] Loaded Bittensor wallet={args.wallet} hotkey={args.hotkey} "
            f"ss58={hotkey_ss58} netuid={args.netuid} uid={uid}",
            flush=True,
        )

    if args.serve_axon:
        if wallet is None:
            raise SystemExit("--serve-axon requires a real Bittensor wallet (cannot be combined with --ephemeral-key)")
        if not args.external_ip:
            raise SystemExit("--serve-axon requires --external-ip <PUBLIC_IPV4>")
        client = BittensorChainClient(
            network=args.network,
            netuid=args.netuid,
            wallet_name=args.wallet,
            hotkey_name=args.hotkey,
        )
        res = client.serve_axon(ip=args.external_ip, port=args.port, netuid=args.netuid)
        print(f"[FireSpread Miner] bt.ServeAxon({args.external_ip}:{args.port}) -> {res}", flush=True)

    miner = _build_miner(args.model, uid=uid, hotkey=hotkey_ss58, custom_name=args.name)
    app = create_miner_app(
        miner=miner,
        signing_keypair=signing_kp,
        require_validator_sig=(not args.allow_unsigned_dev),
        allowed_validators=allowed_validators,
    )
    print(f"[FireSpread Miner] Serving {miner.miner_name} on http://{args.host}:{args.port}/v1/forecast", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
