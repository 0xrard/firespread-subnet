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
| **Miner 1 Hotkey (`EmberML-WindSlope`, UID 1)** | `5HgHBHUG3fDmSZoWTvqm5vPhMLieamnZscbP5HSgcb54ko6T` (extrinsic `8737085-0008`) |
| **First On-Chain Weight Commit** | `CommitWeights` extrinsic **`8737295-0006`** (block `8737295`) |
| **Live Zero-Wallet Web Demo** | https://firespread-subnet-agjc.vercel.app/ |

## Reproducible On-Chain Verification Commands

Judges can verify NetUID `781` directly against Bittensor Testnet using `bittensor` v11:

```bash
python -c "
import bittensor as bt
sub = bt.Subtensor(network='test')
print('Identity:', sub.subnets.subnet_identity(netuid=781))
print('Active:', sub.subnets.subnet_hyperparameters(netuid=781)['subnet_is_active'])
print('Metagraph:', [(n.uid, n.hotkey, str(n.total_stake)) for n in sub.subnets.metagraph(netuid=781)])
"
```

## Notes on Testnet Miner Slots
- Initial neuron registration burn cost on a freshly registered Testnet subnet starts near `~1.0 tTAO` and decays with a 360-block half-life toward `min_burn = 0.0005 tTAO`.
- Validator (`UID 0`) and `EmberML-WindSlope` (`UID 1`) are immediately live on NetUID `781`, and the validator dynamically intersects scored UIDs with the live Testnet metagraph before executing `bt.CommitWeights` so additional reference miners (`miner_physics`, `miner_iso`, `miner_lazy`) seamlessly receive on-chain weights as soon as they register via `BurnedRegister` or `PowRegister`.
