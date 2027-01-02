# Mining on FireSpread (Bittensor Testnet NetUID 781)

FireSpread is a Bittensor wildfire forecasting subnet where miners produce **6–12 hour target wildfire spread probability grids** (`21×21` cells at `1 km` resolution) and are scored automatically against real **NASA FIRMS VIIRS (NOAA-20 & NOAA-21) + MODIS-Aqua** polar satellite overpasses (5–16 hour actual overpass matching window).

*(Stage note: NetUID `781` currently runs 4 solo reference miners `UIDs 1–4`. The only live validator is the scheduled GitHub Actions sync in [`.github/workflows/sync-live-fires.yml`](../.github/workflows/sync-live-fires.yml). That job queries remote miners only when the dedicated CI request-signing secret is configured. **That secret is not configured yet**, and the CI request-signing ss58 has not been published. Until the owner configures the key and publishes its ss58 below, external miners can register and serve an axon, but they are **not scored**. Fail-closed two-way `sr25519` authentication is implemented and tested.)*

### Current scoring status

- **When external miners get scored:** after the owner sets GitHub secret `FIRESPREAD_VALIDATOR_SIGNING_MNEMONIC`, `FIRESPREAD_VALIDATOR_SIGNING_URI`, or `FIRESPREAD_VALIDATOR_SIGNING_SEED`, and publishes the resulting ss58 in the placeholder below. CI then discovers metagraph axons, signs `POST /v1/forecast`, and scores valid signed responses.
- **Before that:** CI skips remote discovery (`--no-discover-axons`) and scores only the local reference miners. A registered external miner is not queried, so it does not appear on the live leaderboard and earns no live weight.
- **After scoring is enabled:** if your endpoint is offline, times out, returns `HTTP 401` (unsigned or not allowlisted), or returns an invalid signature/grid, the round records `source="missing"` with `0.0` score and `0.0` round weight. There is no silent local fallback.

### CI request-signing hotkey (allowlist this): `TBA`

Do **not** invent or guess an address. The owner will replace `TBA` with the ss58 of the dedicated CI request-signing key. That key is separate from the weight-submitting validator hotkey (`UID 0`, `5H6NXwsc9bQ7V5cmQH56ckxwkAnVd9vNNJ7RCYEx6782x2u9`) and is **not** discovered from validator permits.

When the ss58 is published, include it in the miner allowlist:

```bash
python scripts/run_miner.py ... --allowed-validators <VALIDATOR_PERMIT_SS58>,<CI_SS58>
# or
export FIRESPREAD_ALLOWED_VALIDATORS=<VALIDATOR_PERMIT_SS58>,<CI_SS58>
```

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
2. **Fund the coldkey with testnet TAO.** Registration burns test TAO. Official Bittensor docs state the chain `faucet` extrinsic is disabled on testnet (`FaucetDisabled`); it works only on local development chains: [FaucetDisabled](https://www.bittensor.com/docs/errors/chain/FaucetDisabled). The official Opentensor subnet template says to request testnet TAO from the [Bittensor Discord](https://discord.gg/qasY3HA9F9) ([running_on_testnet.md](https://github.com/opentensor/bittensor-subnet-template/blob/main/docs/running_on_testnet.md)). A currently operating community faucet, not run by Bittensor or FireSpread, is [taoswap.org/testnet-faucet](https://taoswap.org/testnet-faucet). Never send a seed, mnemonic, or wallet file.
3. **Register on Testnet NetUID `781`:**
   ```bash
   btcli subnet register --netuid 781 --network test --wallet.name my_miner --wallet.hotkey default
   ```
4. **Launch your hardened HTTP miner (fail-closed validator `sr25519` authentication is ON by default) and advertise your public Axon (`bt.ServeAxon`):**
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
   *(If `--allowed-validators` / `FIRESPREAD_ALLOWED_VALIDATORS` is omitted, the miner auto-loads validator-permit hotkeys from the metagraph and fails closed with `HTTP 401` if discovery fails. Once the CI request-signing ss58 is published above, add it explicitly: permit discovery will not include it. Until that ss58 is published, CI is not querying external miners. Private/loopback/link-local/CGNAT IPs, out-of-range ports, and hostnames resolving to any private IP are rejected by validator SSRF checks.)*
5. **After CI signing is enabled, the scheduled validator discovers your Axon** from the NetUID `781` metagraph (`--discover-axons`; validator UID `0` excluded), sends signed `FireChallenge` requests, persists your signed pre-outcome receipt before the deadline, and scores your forecast against the next NASA VIIRS overpass. If your endpoint is offline, unsigned, or returns an invalid signature/grid, you are recorded as `source="missing"` with `0.0` score and `0.0` round weight (zero silent local fallback).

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
- **Complete probation & stay consistent:** New UIDs complete a mandatory **4-round probation** (`NEWCOMER_PROBATION_ROUNDS = 4`: `weight = 0` during rounds 1–3, entering scoring at round 4) followed by a 4-round ramp (`NEWCOMER_RAMP_ROUNDS = 4`: round 4 pays `0.25×`, then `0.50×`, `0.75×`, `1.00×`). Weight is the normalized EMA (`EMA_ALPHA = 0.25`) of gated pooled skill. You must beat the walk-forward 4-bin climatology baseline by `MIN_SKILL_GATE = 0.01` (`+1%`) pooled skill. Abrupt collapse to flat/uniform garbage immediately cuts banked EMA; missed non-void rounds decay EMA by `EMA_ABSENT_DECAY = 0.90`; cloud-voided rounds freeze EMA unchanged.

---

## 7. Round schedule, voids, and checking your score

- **Schedule:** the live validator is the GitHub Actions cron `17 */2 * * *` (minute 17 of every even UTC hour: `00:17`, `02:17`, …). GitHub may delay or skip scheduled runs. Live challenges use a **`12.0` hour** target horizon. Settlement uses the first NASA VIIRS/MODIS overpass **5–16 hours** after `t0`. Forecasts must be committed before `t0 + horizon − 30 minutes`.
- **Cloud-voided rounds:** a round is voided when max Open-Meteo cloud cover in `T1 ± 1 hour` is **`> 85%`** (`CLOUD_VOID_THRESHOLD_PCT = 85.0`), when cloud data is `unknown`, when the burnable ROI is empty, or when there is zero thermal delta. Voided rounds freeze prior EMA scores.
- **Dashboard:** open [https://firespread-subnet-agjc.vercel.app](https://firespread-subnet-agjc.vercel.app) and the **AI Network** tab. The **`% vs static`** figure is `avg_skill_vs_static`: pooled skill versus the walk-forward 4-bin climatology baseline. Weight stays `0%` during probation (`rounds 1–3`) and while pooled skill is below the `+1%` gate. Until CI signing is enabled, external UIDs will not appear there.
