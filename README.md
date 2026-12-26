<p align="center">
  <img src="docs/logo.jpg" alt="FireSpread Logo" width="128" />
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

Wildfire dynamics vary dramatically by local fuel, slope, wind shifts, and atmospheric dryness. Bittensor creates a **permissionless, continuously verified forecasting marketplace**:
- Independent miners compete with arbitrary architectures (ML, Rothermel physics, cellular automata, satellite fusion).
- Validators evaluate predictions against **unforgeable physical reality** (the next NASA VIIRS satellite overpass 5–16 hours later) — **zero subjective LLM-as-a-judge**.
- The public receives a **reputation-weighted consensus forecast** where lazy or adversarial miners are automatically zeroed out.

---

## Incentive Mechanism Design (Anti-Gaming)

1. **Strictly Proper Scoring Rule:** Evaluated over the active `<= 5 km` Region of Interest (ROI) around `T0` hotspots using `0.60 × Brier + 0.40 × (LogLoss / ln 2)` so Bayes-optimal calibrated probabilities strictly outperform overconfident or uniform guesses.
2. **Anti-Static Skill Gate:** Every miner must strictly beat the static-persistence baseline (`>= +1%` skill); otherwise round score collapses to `0.0`.
3. **Originator Protection & Quadratic Sybil Dilution:** Pairwise hybrid L1 + centered cosine similarity (`>= 0.985`) detects:
   - **Delayed Copycats** (`> 15 ms` after an earlier similar forecast): hard **`0.0`** penalty.
   - **Simultaneous Sybil Clones** (`k` identical hotkeys within `15 ms`): **`1 / k²`** quadratic dilution (splitting into 4 Sybil seats shrinks total coalition reward to `0.25×`).
4. **Cloud-Aware Voiding:** If Open-Meteo cloud cover exceeds `85%` during the satellite evaluation window, the round is safely voided so honest miners are never punished for satellite occlusion.
5. **Reputation-Weighted Consensus:** Public map probabilities aggregate miner grids weighted strictly by EMA Yuma weights, isolating zero-weight adversaries.
6. **1 km Coastline / Ocean Mask (Copernicus 90m DEM):** Every active 1 km fire cell is sampled against Copernicus 90m DEM so ocean and bay cells (`0 m` elevation) are physically masked to `0.0` spread probability, preventing coastal fires (e.g., Waychinicup National Park, Albany WA) from spilling into open water.

---

## Repository Layout

```text
firespread/
├── firespread/
│   ├── config.py           # Grid specs (21x21 @ 1km), NASA FIRMS & Open-Meteo URLs, hyperparameters
│   ├── protocol.py         # Typed FireChallenge, MinerForecast (SHA-256 commit), RoundSettlement
│   ├── scoring.py          # Proper scoring, Anti-Static Gate, Anti-Sybil/Copycat, Cloud Voiding, Consensus
│   ├── chain.py            # Bittensor v11 SDK client (CommitWeights / SetWeights / ServeAxon / Metagraph)
│   ├── network.py          # sr25519 hotkey signing/verification & concurrent HTTP validator client
│   ├── miner_server.py     # Standalone FastAPI signed HTTP Miner node (/v1/forecast & /health)
│   ├── storage.py          # Supabase REST sync (with stale pruning) + JSON snapshot export
│   ├── validator.py        # Walk-forward satellite settlement + hybrid remote/local miner orchestrator
│   ├── data/               # Keyless NASA FIRMS VIIRS, batched Open-Meteo + 24h outlook, 1km Copernicus DEM ocean mask, reverse-geocoding
│   └── miners/             # 4 reference miners (Calibrated ML, Rothermel Wind Physics, Isotropic, Lazy Adversary)
├── scripts/
│   ├── register_testnet_subnet.py  # Registers Testnet NetUID + miners + subnet identity
│   ├── run_miner.py                # Launches a standalone signed HTTP Miner node (+ optional bt.ServeAxon)
│   ├── run_live_cycle.py           # Runs live Australia satellite evaluation + hybrid remote miner queries + on-chain weight commit
│   └── adversarial_sim.py          # 10-seed adversarial proof suite
├── docs/
│   ├── PITCH.md            # 1-page Pitch, Business Model & Go-To-Market brief (HackQuest rubric)
│   ├── TESTNET.md          # Verifiable Bittensor Testnet NetUID 781 deployment receipt (UIDs 0-4)
│   ├── MINING.md           # 5-minute external miner onboarding & sr25519 wire protocol guide
│   └── adversarial_results.json
├── tests/
│   ├── test_scoring.py          # Proper scoring, anti-copycat, quadratic Sybil, cloud voiding & ocean mask tests
│   └── test_network_protocol.py # End-to-end signed HTTP miner, sr25519 anti-spoofing & live TCP validator tests
├── supabase/schema.sql     # Postgres tables + public read-only RLS policies for Vercel frontend
└── web/                    # Next.js 15 + MapLibre GL 3D-tilted satellite fire map & Time-Machine Audit UI
```

---

## Quickstart (Local Verification in < 2 Minutes)

### 1. Python Subnet, Cryptographic Protocol & Anti-Gaming Tests
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run full test suite (14/14: anti-gaming scoring + live sr25519 HTTP miner protocol)
pytest -v

# Run 10-seed adversarial anti-gaming proof
python scripts/adversarial_sim.py

# Optional: run a standalone signed HTTP miner node (see docs/MINING.md for NetUID 781 onboarding)
python scripts/run_miner.py --model physics --port 8092 --ephemeral-key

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
1. Register your subnet on Bittensor Testnet (`bt.RegisterSubnet`):
   ```bash
   python scripts/register_testnet_subnet.py
   ```
2. Paste `supabase/schema.sql` into your Supabase SQL Editor and set `.env` (`SUPABASE_URL`, `SUPABASE_SERVICE_KEY`).
3. Run continuous hourly validator cycles on Testnet:
   ```bash
   docker compose up -d
   ```
4. Import `web/` into Vercel (set `NEXT_PUBLIC_SUPABASE_URL` & `NEXT_PUBLIC_SUPABASE_ANON_KEY`, or deploy directly with the live JSON snapshot).
