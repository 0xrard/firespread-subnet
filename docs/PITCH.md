# FireSpread — Pitch & Go-To-Market Brief

> **One-sentence concept:** A Bittensor subnet where competing AI models forecast 6–12 hour wildfire spread probabilities and are scored automatically against real NASA FIRMS VIIRS satellite overpasses.

- **Hackathon:** 2026 Bittensor Global Hackathon (Track 1: Build a Subnet)
- **Live Bittensor Testnet:** **NetUID `781`** (`SetSubnetIdentity = True`, `StartCall = True`, 5 live neurons UIDs `0–4`, multi-UID `CommitWeights` extrinsic **`8740022-0007`**)
- **Live Zero-Wallet Web Demo:** https://firespread-subnet-agjc.vercel.app/
- **Open-Source Repository:** https://github.com/0xrard/firespread-subnet

---

## 1. The Problem: Everyone Sees Where Fire *Was* — Almost Nobody Sees Where It Is *Going*

Global insured wildfire losses now exceed \$15B+ annually across Australia, North America, and Southern Europe. Yet existing tools leave a critical 6–12 hour blind spot:

- **Public maps (Google Maps Wildfire Tracker, NASA FIRMS):** Show *near real-time* or cumulative *already-burned* areas. They answer *"Where is the fire now?"* — **not** *"Where will the fire front move over the next 6–12 hours?"*
- **Commercial fire-behavior platforms (e.g., OroraTech, Technosylva):** Closed, expensive enterprise black boxes (\$50k–\$500k+/year) built around a single vendor's proprietary model, with no transparent public accuracy audit and zero access for rural citizens, volunteer brigades, or smaller insurers.

**The gap:** Wildfire spread depends on hyper-local interactions between wind shifts, terrain slope, coastline barriers, dryness, and fuel. No single centralized model stays optimal across every biome and fire season.

---

## 2. Why Bittensor Is Structurally Required

FireSpread cannot be replicated as a static API wrapper. Bittensor provides the exact incentive engine needed to continuously produce the world's best calibrated wildfire spread forecast:

1. **Unforgeable Physical Ground Truth & Pre-Outcome Commitments:** Validators issue nonce-bearing challenges (`round_id` + `nonce`) and persist verified pre-outcome receipts (`ValidatorReceiptStore`) strictly before the forecast deadline (`t0 + horizon - 30 min`). Every stored receipt is settled idempotently against the next real **NASA FIRMS VIIRS 375m (`NOAA-20` + `NOAA-21`)** overpass 5–16 hours later — **zero subjective LLM-as-a-judge**.
2. **Heterogeneous Model Competition:** Independent miners run completely different modeling approaches — walk-forward ML, Rothermel-inspired wind-slope advection, neural U-Nets, or geostationary satellite fusion — over a two-way `sr25519`-signed HTTP wire protocol (`firespread/v2`, [`docs/MINING.md`](MINING.md)).
3. **Adversarial & Anti-Gaming Resilience (Post-Audit Hardened):**
   - **Calibrated Climatology Baseline & Burnable Land ROI:** Scored over ocean-masked land cells within `<= 5 km` against a walk-forward Empirical-Bayes calibrated persistence baseline, eliminating free skill from uncalibrated base rates or ocean cells.
   - **Strictly Proper Linear Pooled Scoring (`0.60 Brier + 0.40 LogLoss/ln2`):** Linear signed loss improvement pooled across rounds (with denominator floor and no convex exponent) ensures honest calibrated probabilities strictly outperform extreme-probability gambling. The `>= +1%` skill gate applies to pooled skill before payout.
   - **Structural Residual-Kernel Cluster Anti-Sybil & Arrival-Ordered Copycat Defense:** Delayed exact copycats (`> 200 ms` by validator monotonic arrival time) receive hard `0.0`; simultaneous exact clones suffer `1 / k²` dilution; noisy/shifted/affine Sybil clones share reward across a soft residual-kernel cluster (`1 / N_eff^1.35`).
   - **T1 Cloud-Aware Voiding (`> 85%` or `unknown` at `T1 ± 1h`)** protects honest miners from satellite occlusion.
4. **Robust Consensus Commodity:** Validators aggregate verified miner grids via a capped (`<= 50%` per miner), clipped (`<= 0.92`), ocean-masked **weighted median** (defaulting to calibrated climatology during cold-start) with newcomer ramp (`4` rounds) and absent decay (`0.90×`).

---

## 3. Verifiable On-Chain & Empirical Proof (December 2026)

FireSpread is **live end-to-end** on Bittensor Testnet **NetUID `781`** and continuously syncing live Australian fires via GitHub Actions + Supabase + Vercel at **\$0 infrastructure cost**:

| Proof / Metric | Verified Value (100% Reproducible from Repo Artifacts) |
|---|---|
| **Testnet Subnet** | **NetUID `781`** (`FireSpread`, `StartCall = True`, `yuma_version = 3`, `commit_reveal_weights_enabled = True`, `stake_added = False`) |
| **Live Neurons Registered** | **5 neurons:** Validator (`UID 0`) + 4 reference miners (`UID 1` `8737085-0008`, `UID 2` `8739960-0007`, `UID 3` `8739965-0008`, `UID 4` `8739971-0007`) |
| **Multi-UID On-Chain Weights** | `CommitWeights` extrinsic **`8740022-0007`** (block `8740022`); `LazyStatic` (`UID 4`) zeroed to `0.0000` |
| **Reproducible Walk-Forward Benchmark** | Run `python scripts/reproduce_benchmark.py` (`docs/benchmark_results.json`, 18 real chronological NASA Australia passes, strict `T1 <= next T0` zero-lookahead vs calibrated climatology baseline `Brier 0.0584`, `ProperLoss 0.1650`): **`EmberML-WindSlope`** (`+13.35%` pooled proper skill, `Brier 0.0537`, `LogLoss 0.1919`, `Weight 40.73%`) > `IsotropicKernel` (`+9.64%`, `Brier 0.0566`, `Weight 36.74%`) > `RothermelWind` (`+6.92%`, `Brier 0.0570`, `Weight 22.53%`) > `LazyStatic` (`-188.0%`, `Weight 0.00%`) |
| **Individual Satellite Pass Variance** | Strong hits alongside honest misses when sparse fires stall or shift unexpectedly — all visible publicly in `Proof vs NASA` |
| **Engineering & Security Verification** | **22/22 automated tests passing** (`NO_PROXY=127.0.0.1,localhost pytest -v`): 14 core protocol/scoring tests + 8 dedicated security audit regression tests (`B-01..B-13`, `A1..A5`) + 10-seed adversarial proof (`scripts/adversarial_sim.py` → `docs/adversarial_results.json`) |

---

## 4. Target Market & Go-To-Market (GTM) Strategy

*Stage disclosure: Pre-revenue hackathon MVP (0 paying B2B customers today). Phase 1 proves objective forecast skill and public UX first; commercial pricing below represents illustrative Phase-3 pilot targets.*

FireSpread uses a **Free Public Map → Paid B2B Risk API** distribution wedge:

### Layer 0: Free Citizen Map (Organic Distribution & Trust Engine)
- **Audience:** Rural residents, travelers, volunteer fire brigades, and journalists.
- **Product:** Zero-wallet wildfire forecast map (`https://firespread-subnet-agjc.vercel.app/`) featuring smooth organic 12h spread contours, 24h rain-relief & wind-shift (`>= 60°`) alerts, and transparent `Proof vs NASA` replay.
- **Role in GTM:** Generates organic traffic during active bushfire seasons and serves as an open, auditable accuracy log for prospective enterprise buyers.

### Illustrative Commercial API Tiers (Phase-3 Validator-Monetized Commodity)
| Customer Segment | Pain Point Solved | Product & Illustrative Pilot Pricing |
|---|---|---|
| **1. Property Insurers & Reinsurers** | Live portfolio exposure triage, catastrophe claims staging, parametric triggers | Calibrated 6–12h GeoJSON burn-probability API + historical Brier calibration reports (**\$1,500–\$8,000 / month**) |
| **2. Electric Utilities & Grid Operators** | Transmission corridor encroachment & Public Safety Power Shutoff (PSPS) timing | Corridor webhook alerts + 24h sharp wind-shift (`>= 60°`) & dry-lightning risk feeds (**\$5,000–\$25,000 / month**) |
| **3. Logistics, Forestry & Media** | Highway closure anticipation, timber asset protection, live broadcast overlays | Embeddable forecast contour tiles + alert webhooks (**\$500–\$2,500 / month**) |

### Subnet Tokenomics & Value Flywheel (dTAO Ready)
1. **Supply side (Miners):** Climate/ML researchers, Kaggle competitors, and fire-physics labs join NetUID `781` ([`docs/MINING.md`](MINING.md)) to earn subnet emissions purely on objective satellite accuracy.
2. **Demand side (Validators & Enterprise):** Validators sell SLA-backed API access to the consensus forecast feed (fiat or TAO) and stake/buy subnet alpha to secure validation bandwidth and API query rights.
3. **Compounding moat:** Every satellite overpass adds open, verified out-of-sample ground truth — improving online ML miners while proving accuracy to enterprise buyers.

---

## 5. Scalability & Multi-Region Roadmap

Because **NASA FIRMS VIIRS (`NOAA-20` + `NOAA-21`)**, **Open-Meteo weather**, and **Copernicus 90m DEM** are global and keyless, FireSpread's protocol is **coordinate-agnostic**:

- **Phase 1 — Live Now (Dec 2026 – Jan 2027):** Australia summer bushfire season live on Bittensor Testnet **NetUID `781`** with 4 reference models, full-ROI 1 km coastal ocean masking, 24h fire-weather outlook, and 24/7 automated NASA/Supabase sync.
- **Phase 2 — Multi-Region & Higher Frequency (Q2–Q3 2027):**
  - Expand bounding boxes to **Indonesia (Sumatra/Kalimantan peatland fires + smoke plume)**, **Western North America (US/Canada)**, and **Mediterranean Europe** so the subnet runs active fire challenges year-round across both hemispheres.
  - Add geostationary satellite ingestion (**Himawari-9** for APAC, **GOES-18** for Americas) alongside VIIRS to shrink detection cadence from 6–12h down to 15–30 minutes.
  - Enrich challenge context with **Sentinel-2 NDVI / land-cover fuel layers** so deep-learning miners can separate sharply from simple baselines.
- **Phase 3 — Commercial Mainnet Launch (Q4 2027):**
  - Transition from single Testnet validator to decentralized multi-validator consensus with external third-party miners.
  - Launch metered GeoJSON/Webhook Enterprise API gateway for pilot insurers and utilities.

---

## 6. Honest Current Limitations (What Is *Not* Solved Yet)

We state our exact current constraints upfront rather than hiding them:

1. **Solo-operated reference miners (no external miners onboarded yet):** All 4 miners on NetUID `781` (`UIDs 1–4`) are currently our own reference models deployed to verify end-to-end scoring and adversarial elimination. Dynamic metagraph discovery (`--discover-axons`), zero-fallback identity enforcement, and the hardened `firespread/v2` signed HTTP miner server ([`docs/MINING.md`](MINING.md)) are implemented and regression-tested, while onboarding independent third-party miners is a post-hackathon milestone.
2. **Single validator & triggered on-chain weight commits:** Multi-UID `CommitWeights` (`8740022-0007`) is verified on Testnet from our validator hotkey, while the scheduled GitHub Actions cron syncs NASA/weather data to Supabase without storing private Bittensor hotkeys in CI. Mainnet requires dedicated always-on validator infrastructure and multiple independent validators.
3. **Small evaluation window & missing fuel/vegetation maps:** Live online training currently uses a rolling 7-day NASA VIIRS window (~18 rounds) without Sentinel-2 NDVI/land-cover fuel maps. While `EmberML-WindSlope` leads our reproducible 18-round walk-forward benchmark (`+13.35%` pooled proper skill), individual sparse fires can still score negative when fires stall unexpectedly.
4. **Polar satellite latency (6–12h) & cloud occlusion:** VIIRS polar overpasses occur every 5–16 hours (the UI's `Next NASA pass` badge is an approximate `~6h` dual-satellite estimate), and rounds with `> 85%` cloud cover or missing meteorological data at `T1 ± 1h` are voided. Geostationary Himawari-9/GOES-18 integration is planned for Phase 2.
5. **1 km research resolution (not a life-safety evacuation tool):** FireSpread is explicitly labeled across the UI as an experimental AI forecast for situational awareness and research — never a replacement for official fire-authority evacuation orders.
6. **Zero-budget free-tier hosting:** Phase 1 runs entirely on free tiers (Vercel Hobby, Supabase Free, GitHub Actions, keyless Open-Meteo), which can occasionally hit shared-IP rate limits on non-CI hosts (mitigated via 0.1° spatial deduplication and bounded `<= 12h` / `<= 1.5°` disk cache fallback).
