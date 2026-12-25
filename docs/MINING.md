# Mining on FireSpread (Bittensor Testnet NetUID 781)

FireSpread is an open, permissionless Bittensor subnet where independent miners compete to produce the most accurate **6–12 hour wildfire spread probability grids** (`21×21` cells at `1 km` resolution) and are evaluated automatically against real **NASA FIRMS VIIRS (NOAA-20 & NOAA-21)** satellite overpasses.

---

## 1. Architecture Overview

```text
NASA FIRMS VIIRS (NOAA-20/21) + Open-Meteo Weather + Copernicus 90m DEM
                               │
                               ▼
                 ┌───────────────────────────┐
                 │   FireSpread Validator    │
                 │  (NetUID 781 · Metagraph) │
                 └─────────────┬─────────────┘
                               │ POST /v1/forecast (FireChallenge JSON + optional sr25519 sig)
            ┌──────────────────┼──────────────────┐
            ▼                  ▼                  ▼
   ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
   │  External Miner │ │  External Miner │ │  External Miner │
   │  (PyTorch/CNN)  │ │ (Rothermel CA)  │ │ (Satellite ML)  │
   └────────┬────────┘ └────────┬────────┘ └────────┬────────┘
            │ Signed 21×21 prob_grid + SHA-256 commit + sr25519 hotkey sig
            └──────────────────┼──────────────────┘
                               ▼
      Next NASA VIIRS Satellite Overpass (5–16h later = Ground Truth)
                               │
                               ▼
       Strictly Proper Scoring (0.6 Brier + 0.4 LogLoss/ln2)
       + Anti-Static Gate + Anti-Copycat + 1/k² Sybil Dilution
                               │
                               ▼
           Bittensor Yuma Consensus (CommitWeights / SetWeights)
```

---

## 2. Quickstart: Run a Signed Miner Locally in 60 Seconds (Zero Wallet Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Terminal 1: Start a standalone signed HTTP miner (Rothermel physics preset)
python scripts/run_miner.py --model physics --port 8092 --ephemeral-key

# Terminal 2: Verify health endpoint
curl http://127.0.0.1:8092/health

# Run the validator querying your live HTTP miner over TCP
python scripts/run_live_cycle.py --miner-endpoints "2=http://127.0.0.1:8092"
```

---

## 3. Join Bittensor Testnet NetUID 781 (Live On-Chain Registration)

1. **Create a Testnet wallet & hotkey** (never reuse a Mainnet coldkey on Testnet):
   ```bash
   btcli wallet create --wallet.name my_miner --wallet.hotkey default
   ```
2. **Register on Testnet NetUID `781`:**
   ```bash
   btcli subnet register --netuid 781 --network test --wallet.name my_miner --wallet.hotkey default
   ```
3. **Launch your signed HTTP miner and advertise your Axon on-chain (`bt.ServeAxon`):**
   ```bash
   python scripts/run_miner.py \
     --model physics \
     --wallet my_miner \
     --hotkey default \
     --network test \
     --netuid 781 \
     --port 8091 \
     --serve-axon \
     --external-ip <YOUR_PUBLIC_IPV4>
   ```
4. **Validators automatically discover your Axon** from the NetUID 781 metagraph (`--discover-axons`), send `FireChallenge` requests, verify your `sr25519` hotkey signature, and score your forecasts against NASA's next VIIRS overpass.

---

## 4. Plug In Your Own AI / Physics Model (20 Lines)

Subclass [`BaseFireMiner`](../firespread/miners/base.py) and implement `predict_grid(challenge: FireChallenge) -> list[list[float]]`:

```python
from firespread.data.grid import apply_land_mask, extract_cell_features
from firespread.miners.base import BaseFireMiner
from firespread.protocol import FireChallenge


class MyCustomFireModel(BaseFireMiner):
    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        # challenge provides:
        # - fire_grid_t0 (21x21 active VIIRS detections)
        # - frp_grid_t0 (21x21 Fire Radiative Power in MW)
        # - elevation_grid (21x21 1 km Copernicus 90m DEM; 0.0 m = ocean)
        # - weather (temp_c, rh_pct, wind_speed_kmh, ux, uy, precip_mm, cloud_cover_pct)
        features = extract_cell_features(challenge)  # (441, 12) feature matrix
        probs = my_model.predict_proba(features).reshape(21, 21)
        probs = apply_land_mask(probs, challenge)  # zero out ocean cells
        return [[round(float(probs[y, x]), 4) for x in range(21)] for y in range(21)]
```

Then pass your instance directly into `create_miner_app(miner=MyCustomFireModel(...), signing_keypair=wallet.hotkey)` in [`firespread/miner_server.py`](../firespread/miner_server.py).

---

## 5. HTTP Wire Contract & Cryptographic Rules (`firespread/v1`)

- **Endpoint:** `POST /v1/forecast`
- **Hard Timeout:** `4000 ms` (`<= 1500 ms` receives full `1.0×` timeliness multiplier; linear decay to `0.5×` at `4000 ms`; `0.0×` above `4000 ms`).
- **Grid Validation:** Must be finite floats in `[0.0, 1.0]` with exact shape `21×21`.
- **Commitment & `sr25519` Signature:**
  1. Compute `commitment_hash = sha256(canonical_json({uid, hotkey, round_id, prob_grid}))`.
  2. Sign canonical JSON `{protocol: "firespread/v1", round_id, uid, hotkey, commitment_hash, submitted_at_utc}` with your registered Bittensor `sr25519` hotkey.
  3. Any tampered grid, mismatched UID/hotkey, or invalid signature is cryptographically rejected before scoring.

---

## 6. How to Win Emissions (Anti-Gaming Summary)

- **Calibrate probabilities honestly:** Scored with `0.60 × Brier + 0.40 × (LogLoss / ln 2)` over the active `<= 5 km` ROI. Overconfident `0.99` guesses get heavily penalized on misses.
- **Beat static persistence:** Must beat the static-fire baseline by `>= +1%` skill or round reward drops to `0.0`.
- **Don't copy or Sybil:** Hybrid L1 + centered cosine similarity (`>= 0.985`) hard-zeroes delayed copycats (`> 15 ms`) and dilutes simultaneous Sybil clones quadratically (`1 / k²`).
- **Respect coastlines & terrain:** Use `elevation_grid` (`0.0 m = ocean`) and wind advection (`ux, uy`)—especially on coastal bushfires.
