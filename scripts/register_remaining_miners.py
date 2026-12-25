#!/usr/bin/env python3
"""Daemon watcher that registers remaining FireSpread miners on Testnet NetUID 781 once burn cost decays.

Monitors `sub.subnets.burn(netuid=781)` every 10 minutes. As soon as the coldkey balance covers
the decaying neuron burn cost + tx fee reserve (target <= 0.0012 tTAO), registers
`miner_physics`, `miner_iso`, and `miner_lazy` via `bt.BurnedRegister`, updates
`testnet_deployment.json`, and runs `run_live_cycle.py --submit`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import bittensor as bt
from bittensor.wallet import Wallet

ROOT = Path(__file__).resolve().parent.parent
WALLET_NAME = "firespread_testnet"
REMAINING_MINERS = ["miner_physics", "miner_iso", "miner_lazy"]
DEPLOY_FILE = ROOT / "testnet_deployment.json"
LOG_FILE = ROOT / "data" / "register_remaining_miners.log"


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def parse_tao(val: object) -> float:
    return float(str(val).replace("τ", "").replace("Τ", "").replace(",", "").strip())


def main() -> None:
    deploy = json.loads(DEPLOY_FILE.read_text(encoding="utf-8"))
    netuid = int(deploy["netuid"])
    cold_ss58 = str(deploy["coldkey"])

    sub = bt.Subtensor(network="test")
    log(f"[FireSpread] Watching NetUID {netuid} burn decay for remaining miners: {REMAINING_MINERS}")

    while True:
        try:
            pending = []
            for hk in REMAINING_MINERS:
                mw = Wallet(name=WALLET_NAME, hotkey=hk)
                hk_ss58 = mw.hotkey.ss58_address
                uid = sub.neurons.uid(hotkey_ss58=hk_ss58, netuid=netuid)
                if uid is not None:
                    deploy.setdefault("miners", {})[hk] = {"hotkey": hk_ss58, "uid": int(uid)}
                else:
                    pending.append((hk, mw, hk_ss58))

            if not pending:
                DEPLOY_FILE.write_text(json.dumps(deploy, indent=2), encoding="utf-8")
                log(f"[FireSpread] All 4 miners are now registered on Testnet NetUID {netuid}!")
                break

            burn_tao = parse_tao(sub.subnets.burn(netuid=netuid))
            bal_tao = parse_tao(sub.balances.get(cold_ss58))
            blk = sub.chain.timestamp()["block"]
            log(
                f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC] "
                f"block={blk} netuid={netuid} burn=τ{burn_tao:.6f} bal=τ{bal_tao:.6f} pending={[p[0] for p in pending]}"
            )

            # Register one miner whenever burn is cheap enough to leave fee reserve for the rest
            needed_per_miner = burn_tao + 0.0004
            if bal_tao >= needed_per_miner and burn_tao <= 0.0015:
                hk, mw, hk_ss58 = pending[0]
                log(f"[FireSpread] Registering {hk} ({hk_ss58}) at burn τ{burn_tao:.6f}...")
                r = sub.execute(bt.BurnedRegister(netuid=netuid, hotkey_ss58=hk_ss58), mw)
                time.sleep(3)
                uid = sub.neurons.uid(hotkey_ss58=hk_ss58, netuid=netuid)
                log(f"  [{hk}] BurnedRegister success={r.success} uid={uid} msg={r.message}")
                if uid is not None:
                    deploy.setdefault("miners", {})[hk] = {
                        "hotkey": hk_ss58,
                        "uid": int(uid),
                        "extrinsic_id": getattr(r, "extrinsic_id", None),
                    }
                    DEPLOY_FILE.write_text(json.dumps(deploy, indent=2), encoding="utf-8")
                    # Wait 30s before next registration so burn doesn't spike unnecessarily
                    time.sleep(30)
                    continue

            time.sleep(600)
        except Exception as exc:
            log(f"[FireSpread] Transient RPC error ({exc}); reconnecting in 30s...")
            time.sleep(30)
            try:
                sub = bt.Subtensor(network="test")
            except Exception:
                pass

    log("[FireSpread] Triggering live validator cycle (--submit) with all 4 on-chain miners...")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_live_cycle.py"), "--submit"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        log(proc.stdout.strip())
    if proc.stderr:
        log(f"[STDERR] {proc.stderr.strip()}")
    log(f"[FireSpread] Done (exit={proc.returncode})")


if __name__ == "__main__":
    main()
