<p align="center">
  <img src="docs/logo.png" alt="FireSpread Logo" width="128" />
</p>

# FireSpread — Decentralized Wildfire Spread Forecasting Subnet on Bittensor

> **One-sentence pitch:** A Bittensor subnet where competing AI models forecast 6–12 hour wildfire spread probabilities (matched against actual 5–16 hour NASA FIRMS VIIRS polar satellite overpasses) and earn reputation strictly on objective satellite ground truth.

**Hackathon:** 2026 Bittensor Global Hackathon (Track 1: Build a Subnet)  
**Live Bittensor Testnet NetUID:** **`781`** (`SetSubnetIdentity = True`, `StartCall = True`, 5 live neurons UIDs `0–4`, multi-UID `CommitWeights` extrinsic: **`8740022-0007`** — see [docs/TESTNET.md](docs/TESTNET.md))  
**Live Zero-Wallet Demo (30-Second Judge Walkthrough):** https://firespread-subnet-agjc.vercel.app/  
**Pitch & Go-To-Market Brief:** [docs/PITCH.md](docs/PITCH.md)  
**Phase-1 Active Season Launch Region:** Australia (Mainland + Tasmania — global coordinate-agnostic protocol)  
**Data Sources (100% Open & Keyless):** NASA LANCE FIRMS VIIRS 375m (`NOAA-20` + `NOAA-21`) & Open-Meteo Weather + 90m Copernicus DEM Elevation.

---

## Why Bittensor? (Structural Necessity)

Centralized wildfire spread platforms (e.g., OroraTech) are expensive, closed B2B black boxes, while public satellite feeds (NASA FIRMS) only show **where fire already burned**—not where the front is heading over the next 6–12 hours.

Wildfire dynamics vary dramatically by local fuel, slope, wind shifts, and atmospheric dryness. Bittensor provides a **continuously verified, competitive forecasting marketplace**:
- Independent miners compete with arbitrary architectures (ML, Rothermel-inspired wind-slope physics, isotropic Gaussian diffusion, satellite fusion) over a two-way `sr25519`-signed HTTP wire protocol (`firespread/v2`).
- Validators persist **cryptographically verified pre-outcome commitment receipts** before the forecast deadline and settle predictions against **unforgeable physical reality** (the next NASA VIIRS satellite overpass in the 5–16 hour matching window for a 6–12 hour target horizon) — **zero subjective LLM-as-a-judge**.
- The public receives a **robust reputation-weighted consensus forecast** where lazy, Sybil, or adversarial miners are automatically isolated.

*(Current hackathon stage disclosure: NetUID 781 runs 4 solo-operated reference miners `UIDs 1–4`. Dynamic metagraph discovery `--discover-axons` — excluding validator UID `0` — and persistent `data/validator_state.json` caching are enabled by default in the scheduled GitHub Actions workflow so external miners `UID >= 5` are automatically discovered and queried, while `--submit` stays OFF in CI to keep wallet keys out of CI; on-chain `CommitWeights` is triggered explicitly from the owner's validator host.)*

---

## Incentive Mechanism Design (Round 3 Audit Hardened)

1. **Deterministic Live `round_id`, Pre-Outcome Signed Receipt-Store & Idempotent Settlement (`B-01`):** Live rounds use deterministic canonical IDs per `(cluster_id, t0_utc, horizon_hours)` so repeated cron runs reuse the exact persisted `FireChallenge` (keeping its cryptographic `nonce` & `deadline_utc` intact) and NEVER double-register or double-settle the same satellite overpass. `ValidatorReceiptStore` verifies `sr25519` receipt signatures and anti-backdate timestamps on BOTH ingestion and settlement, excludes post-deadline forecasts from BOTH published consensus and settlement, and settles each `(round_id, uid)` and `(cluster, t0, horizon)` event at most once across restarts. Historical walk-forward passes are explicitly labeled `settlement_mode="historical_bootstrap"` with **`weight = 0.0`** (`reward_enabled=False`) and their diagnostic skill is separated from live `avg_skill_vs_static` (`diagnostic_bootstrap_skill` only).
2. **Walk-Forward 4-Bin Radial Climatology Baseline & Burnable Land ROI Mask (`A1` + `B-12`):** Evaluated over burnable land cells (`DEM > 0m` or active at `T0`) within `<= 5 km` of `T0` hotspots against an equal-round Empirical-Bayes **4-bin radial distance climatology** (`0`, `1.5`, `3.0`, `5.0 km`), updated walk-forward strictly from prior `T1 <= current T0` rounds. Pure distance-only tables without weather, 2-constant persistence, and uniform guesses all fail the `+1%` skill gate (`weight = 0%`). *(DEM elevation is fetched at 1 km resolution within `<= 5.5 km` of T0 hotspots covering the entire `<= 5 km` scoring ROI; cells beyond `5.5 km` default to **`10 m`** generic land and lie outside the scoring ROI. If the Open-Meteo Elevation API fails completely, the grid falls back to `10.0 m` land—failing open to burnable land rather than masking land as ocean.)*
3. **Strictly Proper Linear Pooled Scoring (Official `E[gated]` Horizon), 4-Round Probation & Anti-Banking (`A2`):** Uses `L = 0.60 × Brier + 0.40 × (LogLoss / ln 2)` with undiscounted **signed linear loss improvement** (`baseline_loss - miner_loss`) pooled across rounds (`LOSS_DENOM_FLOOR = 0.05`, no convex exponent). The **multi-round pooled horizon** is the official `E[gated]` optimality horizon (extreme gambling yields `E[gated] <= honest` pooled, even though single-round finite-sample variance can be positive before probation/pooling). New UIDs complete a mandatory **4-round probation (`weight = 0` during rounds 1–3, entering full scoring at round 4)** followed by a 4-round ramp—blocking identity-reset farming (`0/17`) while delaying honest onboarding by only 3 rounds—and a collapse & flat-forecast guard immediately cuts banked EMA if an incumbent degrades to uniform/trivial outputs (tiny residual `copy-baseline ~0.011` is eliminated once the `+1%` pooled gate applies).
4. **Continuous Cliff-Free 4-Channel Anti-Sybil & Soft Arrival-Ordered Cluster Sharing (`A3` + `A4`):**
   - **Zero Threshold Cliff & Calibrated Coalition Credit:** Combines 4 continuous signals—residual cosine (`s_res`), scale/shrink-invariant raw cosine (`s_aff` catching `shrink->mean`), tight raw proximity (`s_prox` catching `climatology ± 0.02` & low-amp smooth noise), and 7-point denoised i.i.d.-noise detection (`s_iid`). Exact simultaneous clones (`l1 <= 0.005`) receive strict quadratic `1 / k²`; non-exact noisy, smooth-noise, and shrink-to-mean coalitions scale as `1 / cluster_mass^1.15`, keeping total coalition credit near `~0.85–1.0` from below (avoiding `0.25–0.42` over-penalty while keeping independent honest physics multipliers healthy).
   - **Soft Arrival Ordering (No Hard-Zero RTT Penalty):** Using validator monotonic arrival timestamps (`200 ms` RTT window), originators (`dt < -200 ms`) keep `1.0×` credit while late identical arrivals (`dt > 200 ms`) receive a smoothly smaller cluster share (not hard `0.0`), preventing false elimination of honest remote miners over normal network latency.
5. **T1 Cloud-Aware Voiding & EMA Freeze Policy (`B-09`):** Evaluates Open-Meteo cloud cover at `T1 ± 1 hour`; rounds with `> 85%` cloud cover, `cloud_data_status = "unknown"`, empty ROI, or zero thermal delta are voided and **intentionally freeze prior EMA scores unchanged** (persisted via `validator_state.json`) so satellite occlusion never penalizes miners.
6. **Robust Anti-Sybil Consensus with `n_eff` Shrinkage & Per-Miner Fault Isolation (`A5` + `B-08`):** Cold-start consensus defaults to calibrated 4-bin climatology; ALL consensus grids are clipped to `[0, 0.92]` and ocean-masked; consensus weights are anti-Sybil cluster-discounted, capped per-miner at **`0.35`** (consensus-only, non-lifting), and shrunk toward calibrated climatology by `n_eff / (n_eff + 1.5)` before weighted-median aggregation—so neither a lone all-ones miner nor an attacker with `w_atk >= 0.25` can flood `441/441` cells, while 3+ honest diverse miners faithfully drive the public map. Invalid-grid submissions receive `0.0` weight and duplicate UIDs are dropped per-miner without aborting the round.
7. **Hardened Two-Way `sr25519` Network Protocol (`firespread/v2`, `B-03/04/06/07`):** Fail-closed validator allowlist (`None` or empty returns `HTTP 401`), canonical int/float `challenge_hash` normalization, pure ASGI streaming `256 KB` body cap (aborts oversized chunked streams mid-flight with `HTTP 413`), strict `21×21` finite matrix validation (`elevation_grid=[]` returns `HTTP 422`), **IP-pinned DNS resolution** (resolves and validates public IPs once, then connects directly to the pinned IP with `Host`/SNI headers and `follow_redirects=False` to prevent TOCTOU DNS rebinding) + clean port `1..65535` rejection, `4.0 s` hard timeout, explicit `source="missing"` records (zero silent local fallback), and `--allow-private-endpoints` opt-in for local dev.

---

## Repository Layout

```text
firespread/
├── firespread/
│   ├── config.py           # Grid specs (21x21 @ 1km), env config loader, 4-bin climatology, anti-Sybil, probation & consensus constants
│   ├── protocol.py         # Typed FireChallenge (deterministic round_id, canonical challenge_hash + nonce), MinerForecast, ForecastReceipt
│   ├── receipt_store.py    # Atomic persistent pre-outcome ReceiptStore with sr25519 sig, event-key & round_id idempotency
│   ├── scoring.py          # 4-bin walk-forward climatology, linear pooled proper scoring, 4-channel anti-Sybil, n_eff-shrunk median consensus
│   ├── chain.py            # Bittensor v11 SDK client (CommitWeights / SetWeights / ServeAxon / Metagraph excluding UID 0 + SSRF guard)
│   ├── network.py          # Two-way bound sr25519 auth (fail-closed), IP-pinned anti-DNS-rebinding client, monotonic arrival, 4.0s timeout
│   ├── miner_server.py     # Hardened FastAPI miner node (pure ASGI streaming 256 KB cap -> 413, 21x21 validation, rate limit, fail-closed auth)
│   ├── storage.py          # Supabase REST sync (safe cluster_id prune + strict status check) + strict allow_nan=False snapshot export
│   ├── validator.py        # Idempotent live round registration, pre-outcome settlement, diagnostic bootstrap (weight=0), zero-lookahead refit
│   ├── data/               # Keyless NASA FIRMS VIIRS (fault-isolated), Open-Meteo + T1 cloud check, <=5.5 km 90m DEM (10m land fallback)
│   └── miners/             # 4 lightweight reference miners (EmberML HistGBM, Rothermel-inspired advection, Gaussian Isotropic, Lazy)
├── scripts/
│   ├── register_testnet_subnet.py  # Registers Testnet NetUID + miners + subnet identity
│   ├── run_miner.py                # Launches a standalone signed HTTP Miner node (fail-closed default + optional bt.ServeAxon)
│   ├── run_live_cycle.py           # Runs live Australia cycle (--discover-axons default ON, --state-file, optional --submit)
│   ├── reproduce_benchmark.py      # Reproducible offline walk-forward benchmark on committed 2026-12-25T18:43:18Z real NASA VIIRS snapshot
│   └── adversarial_sim.py          # Illustrative 12-seed adversarial simulation (lazy, random, copycat, exact Sybil, noisy Sybil)
├── docs/
│   ├── PITCH.md            # 1-page Pitch, Business Model & Go-To-Market brief (HackQuest rubric)
│   ├── TESTNET.md          # Verifiable Bittensor Testnet NetUID 781 deployment receipt (UIDs 0-4)
│   ├── MINING.md           # External miner onboarding, firespread/v2 wire contract & local dev flags
│   ├── benchmark_results.json   # Exact reproducible output of scripts/reproduce_benchmark.py (2026-12-25T18:43:18Z snapshot)
│   └── adversarial_results.json # Illustrative output of scripts/adversarial_sim.py
├── tests/
│   ├── test_scoring.py                   # Proper scoring, soft arrival copycat, quadratic Sybil, cloud voiding & ocean mask tests
│   ├── test_network_protocol.py          # Two-way sr25519 HTTP miner, anti-spoofing & live TCP validator tests
│   └── test_security_audit_regressions.py # Round 1 + Round 2 + Round 3 security audit regression suite (B-01..B-13, A1..A5, §2.11)
├── data/firespread_snapshot.json & web/public/data/firespread_snapshot.json  # Synced 2026-12-25T18:43:18Z real NASA VIIRS snapshot (18 rounds)
├── supabase/schema.sql     # Idempotent Postgres schema + FORCE RLS + write revocation for anon/authenticated
└── web/                    # Next.js 15 + MapLibre GL satellite fire map, Proof vs NASA & AI Network UI
```

---

## Quickstart (Local Verification in < 2 Minutes)

### 1. Python Subnet, Cryptographic Protocol & Security Regression Suite
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run full test suite (40/40: scoring, two-way sr25519 HTTP protocol & Round 1–3 security regressions)
NO_PROXY=127.0.0.1,localhost pytest -v

# Run reproducible offline walk-forward benchmark on committed 2026-12-25T18:43:18Z real NASA VIIRS passes
python scripts/reproduce_benchmark.py

# Run illustrative 12-seed adversarial simulation (lazy, random, copycat, exact Sybil, noisy Sybil)
python scripts/adversarial_sim.py

# Optional: run a standalone local dev miner node (see docs/MINING.md for Testnet NetUID 781 onboarding)
python scripts/run_miner.py --model physics --port 8092 --ephemeral-key --allow-unsigned-dev

# Run live Australia NASA FIRMS + Open-Meteo cycle (discovery ON by default; pass --allow-private-endpoints for localhost dev)
python scripts/run_live_cycle.py
```

### 2. Frontend (Next.js + MapLibre GL)
```bash
cd web
npm install
npm run dev
# Open http://localhost:3000 — zero wallet, zero install required for judges!
```

### 3. Deploy to Bittensor Testnet & Supabase + Vercel
1. Configure `.env` from `.env.example` (`BITTENSOR_NETWORK`, `BITTENSOR_WALLET_NAME`, `BITTENSOR_VALIDATOR_HOTKEY`, `FIRESPREAD_NETUID`, plus optional `SUPABASE_URL` / `SUPABASE_SERVICE_KEY`).
2. Register your subnet on Bittensor Testnet (`bt.RegisterSubnet`):
   ```bash
   python scripts/register_testnet_subnet.py
   ```
3. Paste `supabase/schema.sql` into your Supabase SQL Editor (idempotent, read-only public RLS).
4. Run validator cycles on Testnet (`--discover-axons` is enabled by default; add `--submit` explicitly from your validator wallet host when submitting on-chain weights):
   ```bash
   python scripts/run_live_cycle.py --submit
   ```
5. Import `web/` into Vercel (set `NEXT_PUBLIC_SUPABASE_URL` & `NEXT_PUBLIC_SUPABASE_ANON_KEY`, or deploy directly with the bundled live JSON snapshot).
