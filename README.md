<p align="center">
  <img src="docs/logo.png" alt="FireSpread Logo" width="128" />
</p>

# FireSpread — Decentralized Wildfire Spread Forecasting Subnet on Bittensor

> **One-sentence pitch:** A Bittensor subnet where competing AI models forecast 6–12 hour wildfire spread probabilities and are scored automatically against real NASA FIRMS VIIRS satellite overpasses.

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
- Independent miners compete with arbitrary architectures (ML, Rothermel-inspired wind-slope physics, cellular automata, satellite fusion) over a two-way `sr25519`-signed HTTP wire protocol (`firespread/v2`).
- Validators persist **pre-outcome commitment receipts** before the forecast deadline and settle predictions against **unforgeable physical reality** (the next NASA VIIRS satellite overpass 5–16 hours later) — **zero subjective LLM-as-a-judge**.
- The public receives a **robust reputation-weighted consensus forecast** where lazy, copycat, or adversarial miners are automatically isolated.

*(Current hackathon stage disclosure: NetUID 781 runs 4 solo-operated reference miners `UIDs 1–4` alongside dynamic metagraph discovery `--discover-axons` ready for external miners `UID >= 5`. Scheduled GitHub Actions syncs NASA/weather data and scoring to Supabase 24/7 without storing wallet keys in CI; on-chain `CommitWeights` is submitted from the dedicated validator wallet via `--submit`.)*

---

## Incentive Mechanism Design (Post-Audit Hardened)

1. **Pre-Outcome Receipt-Store & Idempotent Settlement:** Live challenges carry unpredictable validator nonces (`round_id` + `nonce`) and strict commit deadlines (`t0 + horizon - 30 min`). Validators persist verified receipts in `ValidatorReceiptStore` prior to `T1`, reject post-deadline/post-outcome submissions, and settle each `(round_id, uid)` at most once.
2. **Calibrated Climatology Baseline & Burnable Land ROI Mask:** Evaluated over burnable land cells (`DEM > 0m` or active at `T0`) within `<= 5 km` of `T0` hotspots against a walk-forward Empirical-Bayes calibrated climatology baseline (replacing naive uncalibrated persistence so 2-constant and uniform guesses fail the gate, and ocean cells yield zero free skill).
3. **Strictly Proper Linear Pooled Scoring:** Uses `L = 0.60 × Brier + 0.40 × (LogLoss / ln 2)` with **signed linear loss improvement** (`baseline_loss - miner_loss`) pooled across rounds with a denominator floor (`0.05`) and no convex exponent — ensuring honest calibrated probabilities strictly maximize expected reward over extreme-probability gambling. The `>= +1%` skill gate applies to pooled skill before payout.
4. **Structural Residual-Kernel Cluster Anti-Sybil & Arrival-Ordered Copycat Defense:**
   - **Delayed Exact Copycats** (`> 200 ms` after an earlier originator by validator monotonic arrival time): hard **`0.0`** penalty while the originator keeps full `1.0×` credit.
   - **Simultaneous Exact Sybil Clones:** **`1 / k²`** quadratic dilution (`k=4` clones earn `0.25×` total).
   - **Noisy / Shifted / Affine Clones:** Smooth L1-RBF + cosine similarity kernel over forecast residuals (`forecast - climatology_baseline`) shares reward across the similarity cluster (`1 / N_eff^1.35`) so spawning noisy Sybil copies never scales coalition share.
5. **T1 Cloud-Aware Voiding:** Evaluates Open-Meteo cloud cover specifically within `T1 ± 1 hour`; rounds with `> 85%` cloud cover or `status = "unknown"` (missing meteorological data) are safely voided.
6. **Robust Consensus & Persistent EMA Reputation:** Cold-start consensus defaults to calibrated climatology (never uniform unverified miners); per-miner weight is capped at `50%` when `>= 2` miners contribute; `>= 3` miners aggregate via cell-wise **weighted median** clipped to `[0, 0.92]` and ocean-masked. Newcomers ramp from `0.0` prior over `4` rounds and absent miners decay `0.90×` per missed non-void round.
7. **Hardened Two-Way `sr25519` Network Protocol (`firespread/v2`):** Strict `4.0 s` hard timeout (`10.0 s` round deadline), `256 KB` request/response body caps, exact `21×21` grid validation, public-IP SSRF validation on axon discovery, replay-nonce protection, and zero silent local fallback when a remote UID fails.

---

## Repository Layout

```text
firespread/
├── firespread/
│   ├── config.py           # Grid specs (21x21 @ 1km), env config loader, NASA FIRMS & Open-Meteo URLs, hyperparameters
│   ├── protocol.py         # Typed FireChallenge (nonce + challenge_hash), MinerForecast, ForecastReceipt, RoundSettlement
│   ├── receipt_store.py    # Atomic persistent pre-outcome ReceiptStore, idempotent settlement, persistent EMA/pooled state
│   ├── scoring.py          # Calibrated climatology, linear pooled proper scoring, residual-kernel anti-Sybil, robust median consensus
│   ├── chain.py            # Bittensor v11 SDK client (CommitWeights / SetWeights / ServeAxon / Metagraph + public-IP SSRF guard)
│   ├── network.py          # Two-way bound sr25519 signing/verification, monotonic arrival clock, 4.0s strict timeout & 256 KB stream cap
│   ├── miner_server.py     # Hardened FastAPI signed HTTP Miner node (256 KB cap, 21x21 validation, rate limit, auth default ON)
│   ├── storage.py          # Supabase REST sync (safe cluster_id prune + strict status check) + strict JSON snapshot export
│   ├── validator.py        # Pre-outcome receipt settlement + dynamic metagraph miner orchestrator (no silent fallback)
│   ├── data/               # Keyless NASA FIRMS VIIRS (fault-isolated), Open-Meteo + T1 cloud check, full-ROI 90m DEM ocean mask
│   └── miners/             # 4 reference miners (EmberML HistGBM, Rothermel-inspired Wind/Slope, Isotropic, Lazy Adversary)
├── scripts/
│   ├── register_testnet_subnet.py  # Registers Testnet NetUID + miners + subnet identity
│   ├── run_miner.py                # Launches a standalone signed HTTP Miner node (+ optional bt.ServeAxon)
│   ├── run_live_cycle.py           # Runs live Australia satellite evaluation + dynamic metagraph queries + optional on-chain submit
│   ├── reproduce_benchmark.py      # Reproducible offline walk-forward benchmark on committed NASA VIIRS snapshot
│   └── adversarial_sim.py          # 10-seed adversarial proof suite (lazy, random, copycat, exact Sybil, noisy Sybil)
├── docs/
│   ├── PITCH.md            # 1-page Pitch, Business Model & Go-To-Market brief (HackQuest rubric)
│   ├── TESTNET.md          # Verifiable Bittensor Testnet NetUID 781 deployment receipt (UIDs 0-4)
│   ├── MINING.md           # External miner onboarding & firespread/v2 two-way sr25519 wire protocol guide
│   ├── benchmark_results.json   # Exact reproducible output of scripts/reproduce_benchmark.py
│   └── adversarial_results.json # Exact reproducible output of scripts/adversarial_sim.py
├── tests/
│   ├── test_scoring.py                   # Proper scoring, anti-copycat, quadratic Sybil, cloud voiding & ocean mask tests
│   ├── test_network_protocol.py          # Two-way sr25519 HTTP miner, anti-spoofing & live TCP validator tests
│   └── test_security_audit_regressions.py # Regression suite for B-01..B-13 & A1..A5 audit findings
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

# Run full test suite (22/22: scoring, two-way sr25519 HTTP protocol & security audit regressions)
NO_PROXY=127.0.0.1,localhost pytest -v

# Run reproducible offline walk-forward benchmark on real NASA VIIRS passes
python scripts/reproduce_benchmark.py

# Run 10-seed adversarial anti-gaming proof (lazy, random, copycat, exact Sybil, noisy Sybil)
python scripts/adversarial_sim.py

# Optional: run a standalone local dev miner node (see docs/MINING.md for Testnet NetUID 781 onboarding)
python scripts/run_miner.py --model physics --port 8092 --ephemeral-key --allow-unsigned-dev

# Run live Australia NASA FIRMS + Open-Meteo cycle (zero API keys required!)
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
4. Run validator cycles on Testnet (add `--discover-axons --submit` from your validator wallet host when submitting on-chain weights):
   ```bash
   python scripts/run_live_cycle.py --discover-axons --submit
   ```
5. Import `web/` into Vercel (set `NEXT_PUBLIC_SUPABASE_URL` & `NEXT_PUBLIC_SUPABASE_ANON_KEY`, or deploy directly with the bundled live JSON snapshot).
