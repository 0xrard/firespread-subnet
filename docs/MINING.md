# Mining on FireSpread (Bittensor Testnet NetUID 781)

FireSpread is a Bittensor wildfire forecasting subnet where miners produce **6–12 hour wildfire spread probability grids** (`21×21` cells at `1 km` resolution) and are scored automatically against real **NASA FIRMS VIIRS (NOAA-20 & NOAA-21)** satellite overpasses.

*(Stage note: NetUID `781` currently runs 4 solo reference miners `UIDs 1–4`. Dynamic metagraph discovery `--discover-axons` for external miners `UID >= 5` and two-way `sr25519` authentication are implemented and tested; external testnet onboarding is open.)*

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
                               │ POST /v1/forecast (FireChallenge + nonce + sr25519 validator sig)
            ┌──────────────────┼──────────────────┐
            ▼                  ▼                  ▼
   ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
   │  External Miner │ │  External Miner │ │  External Miner │
   │  (PyTorch/CNN)  │ │(Rothermel-insp.)│ │ (Satellite ML)  │
   └────────┬────────┘ └────────┬────────┘ └────────┬────────┘
            │ Signed 21×21 prob_grid + challenge_hash + SHA-256 commit + sr25519 sig
            └──────────────────┼──────────────────┘
                               ▼
      ValidatorReceiptStore (pre-outcome receipt persisted BEFORE t0 + horizon - 30m)
                               ▼
      Next NASA VIIRS Satellite Overpass (5–16h later = Ground Truth)
                               ▼
       Linear Pooled Strictly Proper Scoring (0.6 Brier + 0.4 LogLoss/ln2)
       vs Calibrated Climatology Baseline + Residual-Kernel Cluster Anti-Sybil
                               ▼
           Bittensor Yuma Consensus (CommitWeights / SetWeights)
```

---

## 2. Quickstart: Run a Signed Miner Locally in 60 Seconds (Zero Wallet Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Terminal 1: Start a local dev miner (default binds 127.0.0.1; use --allow-unsigned-dev ONLY for local dev)
python scripts/run_miner.py --model physics --port 8092 --ephemeral-key --allow-unsigned-dev

# Terminal 2: Verify health endpoint
curl http://127.0.0.1:8092/health

# Run the validator querying your live localhost HTTP miner
python scripts/run_live_cycle.py --miner-endpoints "2=http://127.0.0.1:8092" --allow-private-endpoints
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
3. **Launch your hardened HTTP miner (validator `sr25519` authentication is ON by default) and advertise your public Axon (`bt.ServeAxon`):**
   ```bash
   python scripts/run_miner.py \
     --model physics \
     --wallet my_miner \
     --hotkey default \
     --network test \
     --netuid 781 \
     --host 0.0.0.0 \
     --port 8091 \
     --serve-axon \
     --external-ip <YOUR_PUBLIC_IPV4>
   ```
   *(Optionally pass `--allowed-validators <SS58_1>,<SS58_2>`; otherwise the miner auto-loads validator-permit hotkeys from the metagraph. Private/loopback/link-local IPs are rejected by validator SSRF checks.)*
4. **Validators dynamically discover your Axon** from the NetUID `781` metagraph (`--discover-axons`), send signed `FireChallenge` requests, store your pre-outcome receipt before the deadline, and score your forecast against the next NASA VIIRS overpass. If your endpoint is offline or returns an invalid signature/grid, you earn `0.0` for that round (there is no local fallback).

---

## 4. Plug In Your Own AI / Physics Model (20 Lines)

Subclass [`BaseFireMiner`](../firespread/miners/base.py) and implement `predict_grid(challenge: FireChallenge) -> list[list[float]]`:

```python
from firespread.data.grid import apply_land_mask, extract_enriched_features
from firespread.miners.base import BaseFireMiner
from firespread.protocol import FireChallenge


class MyCustomFireModel(BaseFireMiner):
    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        # challenge provides:
        # - fire_grid_t0 (21x21 active VIIRS detections)
        # - frp_grid_t0 (21x21 Fire Radiative Power in MW)
        # - elevation_grid (21x21 full-ROI 1 km Copernicus 90m DEM; 0.0 m = ocean)
        # - weather (temp_c, rh_pct, wind_speed_kmh, ux, uy, precip_mm, antecedent_rain_72h_mm, cloud_cover_pct)
        features = extract_enriched_features(challenge)  # (441, 19) feature matrix
        probs = my_model.predict_proba(features).reshape(21, 21)
        probs = apply_land_mask(probs, challenge)  # zero out ocean cells
        return [[round(float(probs[y, x]), 4) for x in range(21)] for y in range(21)]
```

Then pass your instance directly into `create_miner_app(miner=MyCustomFireModel(...), signing_keypair=wallet.hotkey)` in [`firespread/miner_server.py`](../firespread/miner_server.py).

---

## 5. HTTP Wire Contract & Cryptographic Rules (`firespread/v2`)

- **Endpoint:** `POST /v1/forecast` (`256 KB` strict request & response body cap).
- **Hard Timeout:** Strict **`4000 ms` (`4.0 s`)** enforced in both the HTTP client and scoring (`<= 1500 ms` receives full `1.0×` timeliness multiplier; linear decay to `0.5×` at `4000 ms`; `> 4000 ms` rejected).
- **Grid Validation:** Must be finite floats in `[0.0, 1.0]` with exact shape `21×21`.
- **Two-Way Bound `sr25519` Signatures:**
  1. **Validator → Miner Request:** Signed over `{protocol: "firespread/v2", type: "challenge_request", round_id, challenge_hash, target_uid, target_hotkey, request_nonce, validator, timestamp}` with nonce replay protection (`120 s` freshness window).
  2. **Miner → Validator Response:** Compute `commitment_hash = sha256(canonical_json({uid, hotkey, round_id, prob_grid}))`, echo `challenge_hash`, and sign `{protocol: "firespread/v2", round_id, challenge_hash, netuid, validator_hotkey, nonce, deadline_utc, uid, hotkey, commitment_hash, submitted_at_utc}` with your registered Bittensor `sr25519` hotkey.
  3. Any tampered grid, mismatched challenge/validator/UID/hotkey, stale `submitted_at_utc`, or invalid signature is cryptographically rejected before scoring.

---

## 6. How to Win Emissions (Anti-Gaming Summary)

- **Calibrate probabilities honestly:** Scored with linear pooled `0.60 × Brier + 0.40 × (LogLoss / ln 2)` over burnable land cells within `<= 5 km` ROI. Extreme `0.0001` or `0.99` gambling strictly loses expected reward vs calibrated probabilities.
- **Beat calibrated climatology:** Must beat the walk-forward empirical climatology baseline by `>= +1%` pooled skill (2-constant persistence, uniform guesses, and ocean-only tricks earn `0.0`).
- **Don't copy or Sybil:** Delayed exact copycats (`> 200 ms` by validator monotonic arrival time) receive hard `0.0`; simultaneous exact clones suffer `1 / k²` dilution; noisy/shifted/affine clones share credit across a soft residual-kernel similarity cluster (`1 / N_eff^1.35`).
- **Stay online & consistent:** New miners ramp smoothly over `4` rounds from `0.0` prior EMA; missed non-void rounds decay EMA by `0.90×`.
