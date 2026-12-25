#!/usr/bin/env python3
"""Wait for the Bittensor Testnet global NetworkRateLimit window and register FireSpread.

This script:
1. Monitors the Bittensor Testnet block height until the 720-block global cooldown clears.
2. Submits `bt.RegisterSubnet` with the dedicated testnet-only burner coldkey (`firespread_testnet`).
3. Registers the 4 miner hotkeys (`miner_ml`, `miner_physics`, `miner_iso`, `miner_lazy`) on the new NetUID.
4. Sets on-chain subnet identity metadata (`FireSpread`).
5. Stakes a small buffer of remaining tTAO on the validator hotkey so it holds validator permit/weight.
6. Writes the verified on-chain receipt to `testnet_deployment.json`.
"""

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
VALIDATOR_HOTKEY = "validator"
MINER_HOTKEYS = ["miner_ml", "miner_physics", "miner_iso", "miner_lazy"]
OUT_FILE = ROOT / "testnet_deployment.json"
LOG_FILE = ROOT / "data" / "register_testnet.log"


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def get_latest_subnet_block(sub: bt.Subtensor) -> tuple[int, int, int]:
    st = bt.storage.SubtensorModule
    cur = sub.chain.timestamp()["block"]
    rate_limit = int(sub.query(st.NetworkRateLimit) or 720)
    total = int(sub.query(st.TotalNetworks) or 780)
    latest_blk = 0
    for n in range(max(1, total - 15), total + 5):
        v = sub.query(st.NetworkRegisteredAt, [n])
        if v and int(v) > latest_blk:
            latest_blk = int(v)
    return cur, latest_blk, rate_limit


def main() -> None:
    sub = bt.Subtensor(network="test")
    val_wallet = Wallet(name=WALLET_NAME, hotkey=VALIDATOR_HOTKEY)
    cold_ss58 = val_wallet.coldkeypub.ss58_address
    val_ss58 = val_wallet.hotkey.ss58_address

    log(f"[FireSpread] Coldkey:   {cold_ss58}")
    log(f"[FireSpread] Validator: {val_ss58}")

    # Check if already registered
    existing = sub.neurons.netuids_for_hotkey(hotkey_ss58=val_ss58)
    if existing:
        netuid = int(existing[-1])
        log(f"[FireSpread] Already registered on Testnet NetUID {netuid}")
    else:
        netuid = None
        while netuid is None:
            try:
                cur, latest_blk, rate_limit = get_latest_subnet_block(sub)
                target_blk = latest_blk + rate_limit
                rem = max(0, target_blk - cur)
                bal = sub.balances.get(cold_ss58)
                cost = sub.subnets.subnet_registration_cost()
                log(
                    f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC] "
                    f"block={cur} target={target_blk} rem={rem} (~{rem*12/60:.1f}m) | bal={bal} cost={cost}"
                )
                if rem > 3:
                    sleep_s = min(60, max(12, (rem - 2) * 10))
                    time.sleep(sleep_s)
                    continue

                # Within 3 blocks of opening — poll tightly every 3s and attempt right at target_blk
                while cur < target_blk:
                    time.sleep(3)
                    cur = sub.chain.timestamp()["block"]

                log(f"[FireSpread] Window open at block {cur}! Submitting RegisterSubnet...")
                res = sub.execute(bt.RegisterSubnet(hotkey_ss58=val_ss58), val_wallet)
                log(f"[FireSpread] RegisterSubnet result: success={res.success} msg={res.message}")
                if res.success:
                    time.sleep(3)
                    netuids = sub.neurons.netuids_for_hotkey(hotkey_ss58=val_ss58)
                    if netuids:
                        netuid = int(netuids[-1])
                        log(f"[FireSpread] SUCCESS! Registered NetUID = {netuid}")
                        break
                else:
                    # Could be 1 block early or another builder beat us by 1 block — re-check loop
                    time.sleep(6)
            except Exception as exc:
                log(f"[FireSpread] Transient RPC error ({exc}); reconnecting in 10s...")
                time.sleep(10)
                try:
                    sub = bt.Subtensor(network="test")
                except Exception:
                    pass

    # Register the 4 miner hotkeys via BurnedRegister
    miner_records = {}
    burn_cost = sub.subnets.burn(netuid=netuid)
    log(f"[FireSpread] Neuron burn cost on NetUID {netuid}: {burn_cost}")

    for hk in MINER_HOTKEYS:
        mw = Wallet(name=WALLET_NAME, hotkey=hk)
        hk_ss58 = mw.hotkey.ss58_address
        uid = sub.neurons.uid(hotkey_ss58=hk_ss58, netuid=netuid)
        if uid is not None:
            log(f"  [Miner {hk}] already registered as UID {uid}")
            miner_records[hk] = {"hotkey": hk_ss58, "uid": int(uid)}
            continue
        r = sub.execute(bt.BurnedRegister(netuid=netuid, hotkey_ss58=hk_ss58), mw)
        uid = sub.neurons.uid(hotkey_ss58=hk_ss58, netuid=netuid)
        log(f"  [Miner {hk}] BurnedRegister success={r.success} uid={uid} msg={r.message}")
        miner_records[hk] = {
            "hotkey": hk_ss58,
            "uid": int(uid) if uid is not None else None,
            "extrinsic_id": getattr(r, "extrinsic_id", None),
        }
        time.sleep(2)

    # Set on-chain Subnet Identity
    id_res = sub.execute(
        bt.SetSubnetIdentity(
            netuid=netuid,
            subnet_name="FireSpread",
            github_repo="https://github.com/0xrard/firespread-subnet",
            description="Decentralized 6-12h wildfire spread probability forecasting verified against live NASA FIRMS VIIRS satellite passes (Phase-1: Australia).",
        ),
        val_wallet,
    )
    log(f"[FireSpread] SetSubnetIdentity success={id_res.success} msg={id_res.message}")

    # Stake remaining tTAO buffer on validator hotkey (leave reserve for tx fees)
    free_bal = sub.balances.get(cold_ss58)
    log(f"[FireSpread] Remaining free balance: {free_bal}")
    stake_res = None
    try:
        free_tao = float(str(free_bal).replace("τ", "").replace(",", "").strip())
        if free_tao >= 0.45:
            stake_amt = round(min(0.4, free_tao - 0.15), 3)
            stake_res = sub.execute(
                bt.AddStake(
                    hotkey_ss58=val_ss58,
                    netuid=netuid,
                    amount_tao=stake_amt,
                    slippage_protection=False,
                ),
                val_wallet,
            )
            log(f"[FireSpread] AddStake ({stake_amt} tTAO) success={stake_res.success} msg={stake_res.message}")
    except Exception as exc:
        log(f"[FireSpread] AddStake skipped/error: {exc}")

    # Attempt StartCall to activate emissions/weights if start delay permits
    start_res = None
    try:
        start_res = sub.execute(bt.StartCall(netuid=netuid), val_wallet)
        log(f"[FireSpread] StartCall success={start_res.success} msg={start_res.message}")
    except Exception as exc:
        log(f"[FireSpread] StartCall note: {exc}")

    val_uid = sub.neurons.uid(hotkey_ss58=val_ss58, netuid=netuid)
    ts = sub.chain.timestamp()
    deployment = {
        "network": "test",
        "netuid": netuid,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "block": ts["block"],
        "coldkey": cold_ss58,
        "validator": {
            "hotkey_name": VALIDATOR_HOTKEY,
            "hotkey": val_ss58,
            "uid": int(val_uid) if val_uid is not None else 0,
        },
        "miners": miner_records,
        "identity_set": bool(id_res.success),
        "stake_added": bool(stake_res.success) if stake_res else False,
        "start_call": bool(start_res.success) if start_res else False,
    }
    OUT_FILE.write_text(json.dumps(deployment, indent=2))
    log(f"[FireSpread] Deployment receipt saved to {OUT_FILE}")

    # Trigger live NASA FIRMS cycle + on-chain weight commit immediately
    log("[FireSpread] Triggering live validator cycle (--submit)...")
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
    log(f"[FireSpread] Live cycle finished with exit code {proc.returncode}")


if __name__ == "__main__":
    main()
