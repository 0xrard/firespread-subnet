<p align="center">
  <img src="docs/logo.png" alt="FireSpread Logo" width="128" />
</p>

# FireSpread — Decentralized Wildfire Spread Forecasting Subnet on Bittensor

> **One-sentence pitch:** A Bittensor subnet where competing AI models forecast 6–12 hour wildfire spread probabilities (matched against actual 5–16 hour NASA FIRMS VIIRS polar satellite overpasses) and earn reputation strictly on objective satellite ground truth.

**Hackathon:** 2026 Bittensor Global Hackathon (Track 1: Build a Subnet)  
**Live Bittensor Testnet NetUID:** **`781`** (`SetSubnetIdentity = True`, `StartCall = True`, 5 live neurons UIDs `0–4`, multi-UID `CommitWeights` extrinsic: **`8740022-0007`** — see [docs/TESTNET.md](docs/TESTNET.md))  
**Live Zero-Wallet Demo (30-Second Judge Walkthrough):** https://firespread-subnet-agjc.vercel.app/  
**Miner onboarding:** [docs/MINING.md](docs/MINING.md) · **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md) · **Security:** [SECURITY.md](SECURITY.md)  
**Pitch & Go-To-Market Brief:** [docs/PITCH.md](docs/PITCH.md)  
**Phase-1 Active Season Launch Region:** Australia (Mainland + Tasmania — global coordinate-agnostic protocol)  
**Data Sources (100% Open & Keyless):** NASA LANCE FIRMS VIIRS 375m (`NOAA-20` + `NOAA-21`) + MODIS-Aqua 1km, Open-Meteo Weather (incl. VPD & 0–7cm soil moisture) + 90m Copernicus DEM Elevation, and Esri/Impact Observatory Sentinel-2 10m Land Cover fuel grid.

---

## Why Bittensor? (Structural Necessity)

Centralized wildfire spread platforms (e.g., OroraTech) are expensive, closed B2B black boxes, while public satellite feeds (NASA FIRMS) only show **where fire already burned**—not where the front is heading over the next 6–12 hours.

Wildfire dynamics vary dramatically by local fuel, slope, wind shifts, and atmospheric dryness. Bittensor provides a **continuously verified, competitive forecasting marketplace**:
- Independent miners compete with arbitrary architectures (ML, Rothermel-inspired wind-slope physics, isotropic Gaussian diffusion, satellite fusion) over a two-way `sr25519`-signed HTTP wire protocol (`firespread/v2`).
- Validators persist **cryptographically verified pre-outcome commitment receipts** before the forecast deadline and settle predictions against **unforgeable physical reality** (the next NASA VIIRS satellite overpass in the 5–16 hour matching window for a 6–12 hour target horizon) — **zero subjective LLM-as-a-judge**.
- The public receives a **robust reputation-weighted consensus forecast** where lazy, Sybil, or adversarial miners are automatically isolated.

*(Current hackathon stage disclosure: NetUID 781 runs 4 solo-operated reference miners `UIDs 1–4`. CI queries remote miners only when the dedicated request-signing secret `FIRESPREAD_VALIDATOR_SIGNING_MNEMONIC` or `FIRESPREAD_VALIDATOR_SIGNING_URI` is configured; miners must allowlist that CI hotkey in addition to validator-permit hotkeys. Without that secret, CI skips axon discovery and scores the local reference miners so unsigned requests cannot silently replace them. On-chain weights are submitted automatically from the default-branch GitHub Actions workflow once the owner creates the separate secret `FIRESPREAD_TESTNET_VALIDATOR_HOTKEY`. Until that secret exists, CI does not submit weights. See [docs/WEIGHTS.md](docs/WEIGHTS.md).)*

---

## Incentive Mechanism Design (hardened through four adversarial audit rounds)

1. **Deterministic Live `round_id`, Pre-Outcome Signed Receipt-Store & Idempotent Settlement (`B-01`):** Live rounds use deterministic canonical IDs per `(cluster_id, t0_utc, horizon_hours)` so repeated cron runs reuse the exact persisted `FireChallenge` (keeping its cryptographic `nonce` & `deadline_utc` intact) and NEVER double-register or double-settle the same satellite overpass. `ValidatorReceiptStore` verifies `sr25519` receipt signatures and anti-backdate timestamps on BOTH ingestion and settlement, excludes post-deadline forecasts from BOTH published consensus and settlement, and settles each `(round_id, uid)` and `(cluster, t0, horizon)` event at most once across restarts. Historical walk-forward passes are explicitly labeled `settlement_mode="historical_bootstrap"` with **`weight = 0.0`** (`reward_enabled=False`) and their diagnostic skill is separated from live `avg_skill_vs_static` (`diagnostic_bootstrap_skill` only).
2. **Walk-Forward 4-Bin Radial Climatology Baseline & Burnable Land ROI Mask (`A1` + `B-12`):** Evaluated over burnable land cells (`DEM > 0m` or active at `T0`) within `<= 5 km` of `T0` hotspots against an equal-round Empirical-Bayes **4-bin radial distance climatology** (`0`, `1.5`, `3.0`, `5.0 km`), updated walk-forward strictly from prior `T1 <= current T0` rounds. 2-constant persistence and uniform guesses fail the `+1%` skill gate (`weight = 0%`); a pure distance-only table without weather is snapshot-dependent and does **not** fail universally — on the older 17-round snapshot it pooled `+0.039` skill with `score > 0` in `13/17` rounds, while on the current 18-round snapshot (`2026-12-25T18:43:18Z`) it pooled `-0.011` with `0/18` rounds above zero. *(DEM elevation is fetched at 1 km resolution within `<= 5.5 km` of T0 hotspots covering the entire `<= 5 km` scoring ROI; cells beyond `5.5 km` default to **`10 m`** generic land and lie outside the scoring ROI. If the Open-Meteo Elevation API fails completely, the grid falls back to `10.0 m` land—failing open to burnable land rather than masking land as ocean.)*
3. **Strictly Proper Linear Pooled Scoring (Official `E[gated]` Horizon), 4-Round Probation & Anti-Banking (`A2`):** Uses `L = 0.60 × Brier + 0.40 × (LogLoss / ln 2)` with undiscounted **signed linear loss improvement** (`baseline_loss - miner_loss`) pooled across rounds (`LOSS_DENOM_FLOOR = 0.05`, no convex exponent). The **multi-round pooled horizon** is the official `E[gated]` optimality horizon (extreme gambling yields `E[gated] <= honest` pooled, even though single-round finite-sample variance can be positive before probation/pooling). New UIDs complete a mandatory **4-round probation (`weight = 0` during rounds 1–3, entering full scoring at round 4)** followed by a 4-round ramp—blocking identity-reset farming (`0/17`) while delaying honest onboarding by only 3 rounds—and a collapse & flat-forecast guard immediately cuts banked EMA if an incumbent degrades to uniform/trivial outputs (tiny residual `copy-baseline ~0.011` is eliminated once the `+1%` pooled gate applies).
4. **Continuous Cliff-Free 5-Channel Anti-Sybil & Soft Arrival-Ordered Cluster Sharing (`A3` + `A4`):**
   - **Zero Threshold Cliff & Calibrated Coalition Credit:** Combines 5 continuous, strictly symmetric signals—residual cosine (`s_res`), scale/shrink-invariant raw cosine (`s_aff` catching `shrink->mean`), tight raw proximity (`s_prox`), affine-aligned whiteness-gated i.i.d.-noise detection (`s_iid` catching both pure i.i.d. and hybrid `shrink + i.i.d.` coalitions while separating spatially structured physics diffs via active-diff `std/MAD` and lag-1 autocorrelation `|ac1|`), and core-masked high-pass fine-detail identity (`s_detail` catching smooth-noise clones up to `amp=0.15` without outer-ROI zero-clipping distortion). Exact simultaneous clones (`l1 <= 0.005`) receive strict quadratic `1 / k²`; non-exact noisy, smooth-noise, and shrink-to-mean coalitions scale as `1 / cluster_mass^1.15`, keeping coalition credit near `~0.81–0.99` while keeping honest independent physics near `~0.98` — see *Measured residual limitations* below.
   - **Soft Arrival Ordering (No Hard-Zero RTT Penalty):** Using validator monotonic arrival timestamps (`200 ms` RTT window) with similarity-confidence gating, originators (`dt < -200 ms`) keep `1.0×` credit while late identical arrivals (`dt > 200 ms`) receive a smoothly smaller cluster share (not hard `0.0`), preventing false elimination of honest remote miners over normal network latency.
5. **T1 Cloud-Aware Voiding & EMA Freeze Policy (`B-09`):** Evaluates Open-Meteo cloud cover at `T1 ± 1 hour`; rounds with `> 85%` cloud cover, `cloud_data_status = "unknown"`, empty ROI, or zero thermal delta are voided and **intentionally freeze prior EMA scores unchanged** (persisted via `validator_state.json`) so satellite occlusion never penalizes miners.
6. **Robust Anti-Sybil Consensus with Cluster-Level Trust & Per-Miner Fault Isolation (`A5` + `B-08`):** Cold-start consensus defaults to calibrated 4-bin climatology; ALL consensus grids are clipped to `[0, 0.92]` and ocean-masked; consensus groups similar deviating miners into clusters, applies a non-lifting **per-cluster cap of `0.35`** (consensus-only), and scales trust at **cluster level** (`1 - (1 - 0.14) / n_eff_cluster²`, gated by top-2 cluster agreement) anchored to calibrated climatology before weighted-median aggregation—so lone all-ones (`25/441`), `w_atk >= 0.25` (`9/441`), and `3/5/10` Sybil-only coalitions (`9/441` = baseline) cannot flood the map, while independent honest miners drive the public map. Invalid-grid submissions receive `0.0` weight and duplicate UIDs are dropped per-miner without aborting the round.
7. **Hardened Two-Way `sr25519` Network Protocol (`firespread/v2`, `B-03/04/06/07`):** Fail-closed validator allowlist (`None` or empty returns `HTTP 401`), canonical int/float `challenge_hash` normalization, pure ASGI streaming `256 KB` body cap (aborts oversized chunked streams mid-flight with `HTTP 413`), strict `21×21` finite matrix validation (`elevation_grid=[]` returns `HTTP 422`), **IP-pinned DNS resolution** (resolves and validates public IPs once, then connects directly to the pinned IP with `Host`/SNI headers and `follow_redirects=False` to prevent TOCTOU DNS rebinding) + clean port `1..65535` rejection, `4.0 s` hard timeout, explicit `source="missing"` records (zero silent local fallback), and `--allow-private-endpoints` opt-in for local dev.

**Measured residual limitations (post-Round-4 + A3 & reference-miner hardening; numbers are lab measurements, not guarantees):** (i) *Anti-Sybil smooth-noise & hybrid coalitions (A3):* a `k=4` spatially smooth-noise clone coalition totals `0.881` at `amp=0.10` (`k=8`: `0.752`) and `0.866` at `amp=0.15` (`k=8`: `0.868`; 5-seed median `0.933`, worst tested seed `1.132`; was `1.263`), while hybrid `shrink + i.i.d.` coalitions (`±0.02..±0.04`) drop from `1.221–1.618` to `0.830–0.892`. Honest independent physics (`RothermelWind-CA`) on the 18 snapshot rounds stays at `0.971` stagger / `0.971` simultaneous (min `0.754`, was `0.535 / 0.614`; `EmberML` `0.986 / 0.972`, `ISO` `1.000 / 0.970`). Targeted sparse hybrids (e.g., `shrink + active-cells-only noise`) can still sit slightly above `1.0` (`~1.16`). (ii) *Consensus without honest miners (A5):* `3/5/10` equal-EMA Sybil miners with no honest weighted miner present collapse to the climatology baseline (`9/441` high-risk cells, was `441/441`); a single all-ones miner reaches `25/441`. Very unevenly weighted honest miners still shrink toward the baseline. (iii) *Reference-miner strength (A1):* after upgrading `EmberML-WindSlope` (topological perimeter concavity, scale-safe OOD standardization `sd >= 0.35`, round-unit Empirical-Bayes IRLS, spatial HistGBR) and `RothermelWind-CA` (McArthur FFDI `U * eff_dry^2` hot-dry gale onset + anisotropic flux conservation), both weather-aware reference miners now clear the `+1.0%` strict zero-lookahead walk-forward skill gate across all 3 real Australia NASA datasets (`N = 71` passes): committed 18-round snapshot (`EmberML +2.17%`, `RothermelWind +2.59%`, `ISO +2.17%`), 36 unseen Dec 22–29 passes with real FRP & Sentinel-2 10m fuel (`EmberML +2.29%`, `RothermelWind +1.44%` vs `ISO -6.64%`), and the older 17-round snapshot `f1ea665` (`EmberML +1.71%`, `RothermelWind +1.40%` vs `ISO +0.26%`, up from `-0.30% / -3.81%`). They remain lightweight solo reference models (`+1.4%` to `+2.6%` over hardened 4-bin climatology), leaving substantial headroom for external third-party ML miners.

**Snapshot provenance:** `data/firespread_snapshot.json` and `web/public/data/firespread_snapshot.json` are a **historical artifact dated `2026-12-25T18:43:18Z`** (18 verified rounds), not a fresh live cycle. Its timestamps were normalized to a single `Z` format and its leaderboard converted to the current format (`avg_skill_vs_static = 0.0` because the snapshot contains no live pre-committed rounds, with bootstrap skill reported separately as `diagnostic_bootstrap_skill`); `ema_score`, `normalized_weight`, and `rounds_scored` remain the historical values recorded at generation time. Regenerating a fresh snapshot requires a live validator cycle (NASA FIRMS + Open-Meteo + DEM + Sentinel-2 + chain inputs that are not contained in the artifact).

---

## Repository Layout

```text
firespread/
├── firespread/
│   ├── config.py           # Grid specs (21x21 @ 1km), env config loader, 4-bin climatology, Sentinel-2 fuel map, anti-Sybil & consensus constants
│   ├── protocol.py         # Typed FireChallenge (deterministic round_id, canonical challenge_hash + nonce, optional fuel_grid), MinerForecast, ForecastReceipt
│   ├── receipt_store.py    # Atomic persistent pre-outcome ReceiptStore with sr25519 sig, event-key & round_id idempotency
│   ├── scoring.py          # 4-bin walk-forward climatology, linear pooled proper scoring, 5-channel anti-Sybil, n_eff-shrunk median consensus
│   ├── chain.py            # Bittensor v11 SDK client (CommitWeights / SetWeights / ServeAxon / Metagraph excluding UID 0 + SSRF guard)
│   ├── weight_submit.py    # Testnet-only hotkey secret loading, temp wallet lifecycle, rate-limit/keepalive policy
│   ├── network.py          # Two-way bound sr25519 auth (fail-closed), IP-pinned anti-DNS-rebinding client, monotonic arrival, 4.0s timeout
│   ├── miner_server.py     # Hardened FastAPI miner node (pure ASGI streaming 256 KB cap -> 413, 21x21 validation, rate limit, fail-closed auth)
│   ├── storage.py          # Supabase REST sync (safe cluster_id prune + strict status check + read-back verification) + strict allow_nan=False snapshot export
│   ├── validator.py        # Idempotent live round registration, pre-outcome settlement, cross-seam T1 truth, zero-lookahead refit
│   ├── data/               # Keyless NASA FIRMS VIIRS 375m + MODIS-Aqua 1km, Open-Meteo (VPD/soil/T1 cloud), 90m DEM & Sentinel-2 10m Land Cover fuel
│   └── miners/             # 4 lightweight reference miners (Scale-Safe EmberML, Rothermel-FFDI Plume, Gaussian Isotropic, Lazy)
├── scripts/
│   ├── register_testnet_subnet.py  # Registers Testnet NetUID + miners + subnet identity
│   ├── run_miner.py                # Launches a standalone signed HTTP Miner node (fail-closed default + optional bt.ServeAxon)
│   ├── run_live_cycle.py           # Runs live Australia cycle (--discover-axons default ON, --state-file, --require-supabase, optional --submit)
│   ├── reproduce_benchmark.py      # Reproducible offline walk-forward benchmark on committed 2026-12-25T18:43:18Z real NASA VIIRS snapshot
│   └── adversarial_sim.py          # Illustrative 12-seed adversarial simulation (lazy, random, copycat, exact Sybil, noisy Sybil)
├── docs/
│   ├── PITCH.md            # 1-page Pitch, Business Model & Go-To-Market brief (HackQuest rubric)
│   ├── TESTNET.md          # Verifiable Bittensor Testnet NetUID 781 deployment receipt (UIDs 0-4)
│   ├── WEIGHTS.md          # Automatic testnet weight submission, owner-UID fallback, and secret setup
│   ├── MINING.md           # External miner onboarding, firespread/v2 wire contract & local dev flags
│   ├── benchmark_results.json   # Exact reproducible output of scripts/reproduce_benchmark.py (2026-12-25T18:43:18Z snapshot)
│   └── adversarial_results.json # Illustrative output of scripts/adversarial_sim.py
├── CONTRIBUTING.md         # Fork-based PR workflow, local tests, public vs private bug reports
├── SECURITY.md             # Private vulnerability and incentive-exploit reporting
├── tests/
│   ├── test_scoring.py                   # Proper scoring, soft arrival copycat, quadratic Sybil, cloud voiding & ocean mask tests
│   ├── test_network_protocol.py          # Two-way sr25519 HTTP miner, anti-spoofing & live TCP validator tests
│   ├── test_r4_regressions.py            # Round 4 A3/A5/A1 regressions, live cycle stability, Batch 1–2, live-ops, A3 anti-Sybil & Point 2 miner OOD/skill tests
│   └── test_security_audit_regressions.py # Round 1 + Round 2 + Round 3 security audit regression suite (B-01..B-13, A1..A5, §2.11)
├── data/firespread_snapshot.json & web/public/data/firespread_snapshot.json  # Historical 2026-12-25T18:43:18Z real NASA VIIRS snapshot (18 rounds; see Snapshot provenance)
├── supabase/schema.sql     # Idempotent Postgres schema + FORCE RLS + write revocation for anon/authenticated
└── web/                    # Next.js 15 + MapLibre GL satellite fire map, Proof vs NASA & AI Network UI
```

---

## Quickstart (Local Verification in < 2 Minutes)

### 1. Python Subnet, Cryptographic Protocol & Security Regression Suite
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# Run full test suite (86/86: scoring, two-way sr25519 HTTP protocol, Round 1–4 security, Batch 1–2, live-ops, A3, Point 2, and post-review regressions)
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
4. Run validator cycles on Testnet (`--discover-axons` is enabled by default). Local `--submit` still uses the host wallet. GitHub Actions submits automatically after `FIRESPREAD_TESTNET_VALIDATOR_HOTKEY` is created; see [docs/WEIGHTS.md](docs/WEIGHTS.md).
   ```bash
   python scripts/run_live_cycle.py --submit
   ```
5. Import `web/` into Vercel (set `NEXT_PUBLIC_SUPABASE_URL` & `NEXT_PUBLIC_SUPABASE_ANON_KEY`, or deploy directly with the bundled live JSON snapshot).

### 4. What the scheduled GitHub Actions sync actually does
The workflow in `.github/workflows/sync-live-fires.yml` runs about every two hours and:
- Restores cached DEM/geocode files and `data/validator_state.json`, then restores that state from the private Supabase backup if the local file is missing.
- Aborts if a configured Supabase restore fails for a transient reason, or if local state is corrupt and cannot be recovered. It does **not** start empty and overwrite a good remote backup.
- Signs miner HTTP requests only when `FIRESPREAD_VALIDATOR_SIGNING_MNEMONIC` or `FIRESPREAD_VALIDATOR_SIGNING_URI` is set. That request-signing key is separate from the weight-submitting validator hotkey.
- Discovers and queries remote axons only when that signing secret is present. If remote miners are queried and none answer, the published snapshot sets `zero_remote_miners_answered=true` and the job exits nonzero.
- Without the signing secret, CI skips remote discovery, keeps the local reference miners, and still syncs NASA FIRMS / weather / Supabase.
- On the default branch, if `FIRESPREAD_TESTNET_VALIDATOR_HOTKEY` is configured, the same cycle submits the latest testnet weights. The hotkey is loaded into a temporary wallet, checked against registered UID 0, and deleted afterwards. If every miner score is zero, the validator submits the owner-UID fallback instead of leaving stale weights on chain. See [docs/WEIGHTS.md](docs/WEIGHTS.md).
- Before that weight secret exists, CI does not submit weights and does not fail for the missing secret.

Do **not** run the Docker Compose validator loop against the same Supabase project as this GitHub workflow. The two schedulers keep separate local state and can overwrite each other's remote `validator_state` and live snapshot. Compose also leaves `--submit` OFF unless you add it explicitly, and the compose miner binds `0.0.0.0` and requires `FIRESPREAD_ALLOWED_VALIDATORS` (or a reachable metagraph allowlist) instead of an ephemeral fail-closed key.
