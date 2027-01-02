# Mining on FireSpread (Bittensor Testnet NetUID 781)

FireSpread is a Bittensor wildfire forecasting subnet where miners produce **6–12 hour target wildfire spread probability grids** (`21×21` cells at `1 km` resolution) and are scored automatically against real **NASA FIRMS VIIRS (NOAA-20 & NOAA-21) + MODIS-Aqua** polar satellite overpasses (5–16 hour actual overpass matching window).

*(Stage note: NetUID `781` currently runs 4 solo reference miners `UIDs 1–4`. Dynamic metagraph discovery `--discover-axons` is enabled by default on a validator host that has a request-signing key. The scheduled CI sync queries remote axons only when the dedicated CI signing secret is configured; otherwise it scores local reference miners. Fail-closed two-way `sr25519` authentication is implemented and tested; external testnet onboarding is open.)*

---

## 1. Architecture Overview

```text
NASA FIRMS VIIRS (NOAA-20/21) + MODIS-Aqua + Open-Meteo (Weather/VPD/Soil) + 90m DEM + Sentinel-2 Fuel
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
      ValidatorReceiptStore (signed pre-outcome receipt persisted BEFORE t0 + horizon - 30m)
                               ▼
      Next NASA VIIRS Satellite Overpass (5–16h matching window = Ground Truth)
                               ▼
       Linear Pooled Strictly Proper Scoring (0.6 Brier + 0.4 LogLoss/ln2)
       vs 4-Bin Walk-Forward Climatology + Continuous 1/N_eff^2 Anti-Sybil
                               ▼
           Bittensor Yuma Consensus (CommitWeights / SetWeights)
```

---

## 2. Quickstart: Run a Signed Miner Locally in 60 Seconds (Zero Wallet Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Terminal 1: Start a local dev miner
# - Default binds 127.0.0.1 and enforces fail-closed validator sr25519 auth.
# - For local dev, pass EITHER --allowed-validators <VALIDATOR_SS58> OR --allow-unsigned-dev.
python scripts/run_miner.py --model physics --port 8092 --ephemeral-key --allow-unsigned-dev

# Terminal 2: Verify health endpoint
curl http://127.0.0.1:8092/health

# Run the validator querying your live localhost HTTP miner
# (--allow-private-endpoints is required to permit 127.0.0.1/private IPs; default production blocks private IPs)
python scripts/run_live_cycle.py --no-discover-axons --miner-endpoints "2=http://127.0.0.1:8092" --allow-private-endpoints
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
3. **Launch your hardened HTTP miner (fail-closed validator `sr25519` authentication is ON by default) and advertise your public Axon (`bt.ServeAxon`):**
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
   *(Optionally pass `--allowed-validators <SS58_1>,<SS58_2>`; otherwise the miner auto-loads validator-permit hotkeys from the metagraph and fails closed with `HTTP 401` if discovery fails. If GitHub Actions CI is configured with the dedicated request-signing secret `FIRESPREAD_VALIDATOR_SIGNING_MNEMONIC` / `FIRESPREAD_VALIDATOR_SIGNING_URI`, also allowlist that CI hotkey: it is separate from the weight-submitting validator hotkey and is not discovered from validator permits. Private/loopback/link-local/CGNAT IPs, out-of-range ports, and hostnames resolving to any private IP are rejected by validator SSRF checks.)*
4. **Validators dynamically discover your Axon** from the NetUID `781` metagraph (`--discover-axons`, default ON; validator UID `0` excluded), send signed `FireChallenge` requests, persist your signed pre-outcome receipt before the deadline, and score your forecast against the next NASA VIIRS overpass. If your endpoint is offline or returns an invalid signature/grid, you are recorded as `source="missing"` with `0.0` score and `0.0` round weight (zero silent local fallback).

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
        # - fire_grid_t0 (21x21 active VIIRS + MODIS-Aqua detections)
        # - frp_grid_t0 (21x21 Fire Radiative Power in MW)
        # - elevation_grid (21x21 Copernicus 90m DEM fetched within <=5.5 km of hotspots; 0.0 m = ocean; >5.5 km or failed fetch defaults to 10.0 m generic land)
        # - fuel_grid (optional 21x21 Sentinel-2 10m Land Cover burnable fuel load [0..1]; 0.0 = water/ice, 0.10-0.15 = bare/urban, 0.85-0.95 = grass/forest)
        # - weather (temp_c, rh_pct, wind_speed_kmh, ux, uy, precip_mm, antecedent_rain_72h_mm, cloud_cover_pct, optional vpd_kpa & soil_moisture)
        features = extract_enriched_features(challenge)  # (441, 26) feature matrix
        probs = my_model.predict_proba(features).reshape(21, 21)
        probs = apply_land_mask(probs, challenge)  # zero out ocean cells
        return [[round(float(probs[y, x]), 4) for x in range(21)] for y in range(21)]
```

Then pass your instance directly into `create_miner_app(miner=MyCustomFireModel(...), signing_keypair=wallet.hotkey, allowed_validators={...})` in [`firespread/miner_server.py`](../firespread/miner_server.py).

---

## 5. HTTP Wire Contract & Cryptographic Rules (`firespread/v2`)

- **Endpoint:** `POST /v1/forecast` with a pure ASGI **streaming `256 KB` body cap** (oversized chunked bodies without `Content-Length` are terminated mid-stream with `HTTP 413` before full buffering).
- **Hard Timeout:** Strict **`4000 ms` (`4.0 s`)** enforced in both the HTTP client and scoring (`<= 1500 ms` receives full `1.0×` timeliness multiplier; linear decay to `0.5×` at `4000 ms`; `> 4000 ms` rejected).
- **Strict Matrix Validation:** `fire_grid_t0`, `frp_grid_t0`, `elevation_grid`, optional `fuel_grid` (`[0.0, 1.0]`), and returned `prob_grid` must all be finite floats with exact shape **`21×21`** (empty `elevation_grid=[]` or out-of-range `fuel_grid` is explicitly rejected with **`HTTP 422`**; returned probabilities must lie in `[0.0, 1.0]`).
- **Two-Way Bound `sr25519` Signatures (Fail-Closed) & IP-Pinned Transport:**
  1. **Validator → Miner Request:** Signed over `{protocol: "firespread/v2", type: "challenge_request", round_id, challenge_hash, target_uid, target_hotkey, request_nonce, validator, timestamp}` with canonical float/int `challenge_hash` normalization and nonce replay protection (`120 s` freshness window). If `allowed_validators` is unconfigured (`None`) or empty, the server fails closed (`HTTP 401`). The validator resolves hostname DNS once, verifies every IP is public, and pins the validated IP on connect (`Host`/SNI preserved, `follow_redirects=False`).
  2. **Miner → Validator Response:** Compute `commitment_hash = sha256(canonical_json({uid, hotkey, round_id, prob_grid}))`, echo `challenge_hash`, and sign `{protocol: "firespread/v2", round_id, challenge_hash, netuid, validator_hotkey, nonce, deadline_utc, uid, hotkey, commitment_hash, submitted_at_utc}` with your registered Bittensor `sr25519` hotkey.
  3. Any tampered grid, mismatched challenge/validator/UID/hotkey, stale/backdated `submitted_at_utc`, or invalid signature is cryptographically rejected both on receipt ingestion and before settlement.

---

## 6. How to Win Emissions (Anti-Gaming Summary)

- **Calibrate probabilities honestly (pooled horizon):** Scored with undiscounted linear pooled `0.60 × Brier + 0.40 × (LogLoss / ln 2)` over burnable land cells within `<= 5 km` ROI. The **multi-round pooled horizon** is the official optimality horizon (`E[gated]` of extreme `0.0001`/`0.99` gambling is `<= honest` pooled).
- **Beat the 4-bin radial climatology baseline:** Must beat the walk-forward equal-round 4-bin radial baseline (`0`, `1.5`, `3.0`, `5.0 km`) by `>= +1%` pooled skill (2-constant persistence, uniform guesses, and ocean-only tricks earn `0.0`; a pure distance-only table is snapshot-dependent — `+0.039` pooled on the older 17-round snapshot, `-0.011` on the current 18-round snapshot — so do not rely on distance alone).
- **Don't copy or Sybil:** Continuous cliff-free 5-channel cluster sharing penalizes exact simultaneous clones quadratically (`1 / k²`) and scales noisy, smooth-noise, and shrink-to-mean coalitions by `1 / cluster_mass^1.15` (exact/shrink/i.i.d. coalition totals near `~0.85–1.0`; a measured `k=4` smooth-noise total of `0.988` after Round 4 (amplitude `0.15`: `1.263`) — see README measured limitations). Late identical arrivals (`> 200 ms` by validator monotonic arrival time) receive a smoothly smaller cluster share rather than a hard `0.0` cliff, while originators keep `1.0×` credit.
- **Complete probation & stay consistent:** New UIDs complete a mandatory **4-round probation** (`weight = 0` during rounds 1–3, entering full scoring at round 4) followed by a 4-round ramp—blocking identity-reset farming (`0/17`) while delaying honest onboarding by only 3 rounds. Abrupt collapse to flat/uniform garbage immediately cuts banked EMA; missed non-void rounds decay EMA by `0.90×`; cloud-voided rounds freeze EMA unchanged.
