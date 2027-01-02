# FireSpread — Bittensor Testnet On-Chain Deployment Receipt

This document records the live, verifiable Bittensor Testnet deployment for **FireSpread** (Track 1: Build a Subnet, 2026 Bittensor Global Hackathon).

## Live Subnet Summary

| Field | Value |
|---|---|
| **Network** | Bittensor Testnet (`wss://test.finney.opentensor.ai:443`) |
| **NetUID** | **`781`** |
| **Subnet Name (On-Chain Identity)** | `FireSpread` (`SetSubnetIdentity = True`) |
| **StartCall Activated** | `True` (`subnet_is_active = True`, `yuma_version = 3`, `commit_reveal_weights_enabled = True`) |
| **Registration Block** | `8737079` (2026-12-25 UTC) |
| **Subnet Owner / Coldkey (Testnet-only)** | `5HfvHjrEbRezLKGvgCiihyJmnZkDBMZxqKAmX6hVaB43LFTs` |
| **Validator Hotkey (UID 0)** | `5H6NXwsc9bQ7V5cmQH56ckxwkAnVd9vNNJ7RCYEx6782x2u9` |
| **Miner 1 (`EmberML-WindSlope`, UID 1)** | `5HgHBHUG3fDmSZoWTvqm5vPhMLieamnZscbP5HSgcb54ko6T` (extrinsic `8737085-0008`) |
| **Miner 2 (`RothermelWind-CA`, UID 2)** | `5CMJ4BpunR3tDeb3RZFZL53EysLveJvWcK6ZouSfoedbkUm6` (extrinsic `8739960-0007`) |
| **Miner 3 (`IsotropicKernel-Base`, UID 3)** | `5FQxp5a1iNtpthGS5RqWW9LTSaZnMcF9j9RhSVxCoFfovDeB` (extrinsic `8739965-0008`) |
| **Miner 4 (`LazyStatic-Adversary`, UID 4)** | `5EhBmKFPv5UycpSmUYYLTUzmsKK5N3dFSBScBcate1oQ26iD` (extrinsic `8739971-0007`) |
| **First On-Chain Weight Commit** | `CommitWeights` extrinsic **`8737295-0006`** (block `8737295`) |
| **Multi-UID Weight Commit (UIDs 1–4)** | `CommitWeights` extrinsic **`8740022-0007`** (block `8740022`; `LazyStatic` UID 4 zeroed to `0.0000`) |
| **Live Zero-Wallet Web Demo** | https://firespread-subnet-agjc.vercel.app/ |

## Reproducible On-Chain Verification Commands

Judges can verify NetUID `781` (all 5 active neurons: UID `0` validator + UIDs `1–4` competing miners) directly against Bittensor Testnet using `bittensor`:

```bash
python -c "
import bittensor as bt
sub = bt.Subtensor(network='test')
print('Identity:', sub.subnets.subnet_identity(netuid=781))
print('Active:', sub.subnets.subnet_hyperparameters(netuid=781)['subnet_is_active'])
print('Metagraph:', [(n.uid, n.hotkey, str(n.total_stake)) for n in sub.subnets.metagraph(netuid=781)])
"
```

## On-Chain Multi-Miner Competition Verified
- All 5 reference neurons (1 validator + 4 competing miners: ML, Rothermel-inspired Wind/Slope Physics, Isotropic Diffusion Baseline, and Lazy Static Adversary) are registered live on Bittensor Testnet **NetUID `781`**.
- The validator evaluates every miner against real NASA FIRMS VIIRS 375m satellite overpasses (target 6–12h spread horizon; 5–16h actual polar overpass matching window), dynamically intersects scored UIDs with the live Testnet metagraph, and submits normalized weights via `bt.CommitWeights` (commit-reveal enabled), assigning `0.0000` weight to `LazyStatic-Adversary` (`UID 4`).
- Automatic default-branch GitHub Actions submission is documented in [`docs/WEIGHTS.md`](WEIGHTS.md). As of 2027-01-02, UID 0 last set weights at block `8740022` and was inactive (`activity_cutoff = 5000`). The all-zero fallback is weight `1.0` on owner UID `0`, which is valid because `min_allowed_weights = 1` and owner-hotkey miner emission is burned (`RecycleOrBurn = Burn`).
- External third-party miners can join NetUID `781` at any time by following [`docs/MINING.md`](MINING.md).
