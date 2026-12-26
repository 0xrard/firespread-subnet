#!/usr/bin/env python3
"""Run a full live FireSpread validator cycle on real Australia NASA FIRMS + Open-Meteo data.

Outputs:
- `data/firespread_snapshot.json`
- `web/public/data/firespread_snapshot.json` (served directly by Next.js frontend / fallback)
- Optional Supabase sync (if SUPABASE_URL & SUPABASE_SERVICE_KEY are configured)
- Optional Bittensor Testnet CommitWeights/SetWeights (if --submit and testnet_deployment.json exists)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Load local .env if present (never overrides already-exported secure environment variables)
_env_file = ROOT / ".env"
if _env_file.exists():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            if _v.strip():
                os.environ.setdefault(_k.strip(), _v.strip())

from firespread.chain import BittensorChainClient
from firespread.config import load_runtime_config
from firespread.network import FireSpreadNetworkClient
from firespread.storage import FireSpreadStorage
from firespread.validator import FireSpreadValidator, build_default_miners


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FireSpread live Australia cycle")
    parser.add_argument("--submit", action="store_true", help="Submit normalized weights to Bittensor Testnet")
    parser.add_argument("--max-clusters", type=int, default=12)
    parser.add_argument("--max-rounds", type=int, default=18)
    parser.add_argument(
        "--miner-endpoints",
        default="",
        help="Optional comma-separated UID=URL list for live HTTP miners (e.g. '1=http://127.0.0.1:8091,2=http://127.0.0.1:8092')",
    )
    parser.add_argument(
        "--discover-axons",
        dest="discover_axons",
        action="store_true",
        default=True,
        help="Auto-discover live miner HTTP Axons advertised on Bittensor metagraph (enabled by default; UIDs >= 1)",
    )
    parser.add_argument(
        "--no-discover-axons",
        dest="discover_axons",
        action="store_false",
        help="Disable automatic metagraph Axon discovery (offline/local testing only)",
    )
    parser.add_argument(
        "--state-file",
        default=str(ROOT / "data" / "validator_state.json"),
        help="Path to persistent receipt-store & EMA state JSON",
    )
    parser.add_argument(
        "--allow-private-endpoints",
        action="store_true",
        help="Permit localhost/private miner URLs (local development/testing only; default False)",
    )
    args = parser.parse_args()

    deploy_file = ROOT / "testnet_deployment.json"
    cfg = load_runtime_config(deploy_file=deploy_file)
    deploy_info = cfg["deploy_info"]
    netuid = cfg["netuid"]

    chain_client = BittensorChainClient(
        network=cfg["network"],
        netuid=netuid,
        wallet_name=cfg["wallet_name"],
        hotkey_name=cfg["validator_hotkey"],
    )

    # Attempt to load validator signing keypair when available (needed to sign requests to auth-enforced miners)
    validator_kp = None
    try:
        validator_kp = chain_client.wallet().hotkey
    except Exception:
        validator_kp = None

    remote_endpoints: dict[int, str] = {}
    if args.miner_endpoints:
        for pair in args.miner_endpoints.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                remote_endpoints[int(k.strip())] = v.strip()

    miners = build_default_miners(deploy_info)
    net_client = FireSpreadNetworkClient(
        validator_keypair=validator_kp,
        allow_private_endpoints=args.allow_private_endpoints,
    )
    validator = FireSpreadValidator(
        miners=miners,
        chain_client=chain_client,
        remote_endpoints=remote_endpoints,
        network_client=net_client,
        state_path=Path(args.state_file),
        discover_metagraph_miners=args.discover_axons,
        allow_private_endpoints=args.allow_private_endpoints,
    )

    print(
        f"[FireSpread] Running live Australia cycle (network={cfg['network']}, netuid={netuid}, "
        f"submit={args.submit}, discover_axons={args.discover_axons}, "
        f"remote_miners={len(validator.remote_endpoints)}, state={args.state_file})...",
        flush=True,
    )
    payload = validator.run_live_cycle(
        max_clusters=args.max_clusters,
        max_verified_rounds=args.max_rounds,
        submit_on_chain=args.submit,
    )

    st = payload["subnet_status"]
    if st.get("last_weights_tx"):
        deploy_info["last_weights_tx"] = st["last_weights_tx"]
        deploy_info["last_weights_mode"] = st.get("last_weights_mode", "commit_weights")
        deploy_info["last_weights_block"] = st.get("current_block")
        if deploy_file.exists():
            deploy_file.write_text(json.dumps(deploy_info, indent=2))
    elif deploy_info.get("last_weights_tx"):
        st["last_weights_tx"] = deploy_info["last_weights_tx"]
        st["last_weights_mode"] = deploy_info.get("last_weights_mode", "commit_weights")

    storage = FireSpreadStorage(
        snapshot_paths=[
            ROOT / "data" / "firespread_snapshot.json",
            ROOT / "web" / "public" / "data" / "firespread_snapshot.json",
        ]
    )
    written = storage.write_snapshot(payload)
    supa_res = storage.sync_supabase(payload)

    print("\n=== FIRESPREAD LIVE CYCLE SUMMARY ===")
    print(f"  Testnet NetUID:         {st['netuid']} (block {st['current_block']})")
    print(f"  Australia 7d VIIRS:     {st['total_detections_7d']:,} detections ({st['detections_24h']:,} in last 24h)")
    print(f"  Spreading Clusters:     {st['active_clusters_count']}")
    print(f"  Verified Rounds:        {st['verified_rounds_count']} (voided cloud rounds: {st['voided_cloud_rounds']})")
    print(f"  Live 12h Forecasts:     {len(payload['live_forecasts'])}")
    print("\n=== MINER LEADERBOARD (REAL NASA SATELLITE GROUND TRUTH) ===")
    for m in payload["miner_leaderboard"]:
        print(
            f"  UID {m['uid']} | {m['miner_name']:22s} | Brier={m['avg_brier']:.4f} | "
            f"Skill={m['avg_skill_vs_static']:+.1%} | Weight={m['normalized_weight']:.4f}"
        )
    print(f"\n  Snapshots written: {written}")
    print(f"  Supabase sync:     {supa_res}")


if __name__ == "__main__":
    main()
