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

1. **Unforgeable Physical Ground Truth:** Every forecast is scored automatically against the next real **NASA FIRMS VIIRS 375m (`NOAA-20` + `NOAA-21`)** satellite overpass 5–16 hours later. There is **zero subjective LLM-as-a-judge** and no human labeling bottleneck.
2. **Heterogeneous Model Competition:** Independent miners run completely different modeling approaches — walk-forward ML, Rothermel wind-slope physics, neural U-Nets, or geostationary satellite fusion — over a clean, cryptographically signed (`sr25519`) HTTP wire protocol ([`docs/MINING.md`](MINING.md)).
3. **Adversarial & Anti-Gaming Resilience:**
   - **Strictly Proper Scoring Rule (`0.60 Brier + 0.40 LogLoss/ln2`)** rewards true calibrated probabilities over overconfident guesses.
   - **Anti-Static Skill Gate (`>= +1%`)** automatically zeroes lazy persistence miners (`LazyStatic-Adversary` = `0.0000` weight on-chain).
   - **Originator Protection & Quadratic Sybil Dilution (`1/k²`)** penalizes delayed copycats (`0.0`) and makes Sybil cloning strictly unprofitable.
   - **Cloud-Aware Voiding (`> 85%` cloud cover)** protects honest miners from satellite occlusion.
4. **Superior Consensus Commodity:** Validators aggregate top-weighted miner grids into a single **reputation-weighted consensus forecast** that outperforms isolated baselines and automatically isolates bad actors.

---

## 3. Verifiable On-Chain & Empirical Proof (December 2026)

FireSpread is **live end-to-end** on Bittensor Testnet **NetUID `781`** and continuously syncing live Australian fires via GitHub Actions + Supabase + Vercel at **\$0 infrastructure cost**:

| Proof / Metric | Verified Live Value (Honest Snapshot) |
|---|---|
| **Testnet Subnet** | **NetUID `781`** (`FireSpread`, `StartCall = True`, `yuma_version = 3`, `commit_reveal_weights_enabled = True`) |
| **Live Neurons Registered** | **5 neurons:** Validator (`UID 0`) + 4 reference miners (`UID 1` `8737085-0008`, `UID 2` `8739960-0007`, `UID 3` `8739965-0008`, `UID 4` `8739971-0007`) |
| **Multi-UID On-Chain Weights** | `CommitWeights` extrinsic **`8740022-0007`** (block `8740022`); `LazyStatic` (`UID 4`) zeroed to `0.0000` |
| **36-Round Walk-Forward Benchmark** | Strict zero-lookahead evaluation across 36 real chronological NASA Australia passes: **`EmberML v2 (19-feature HistGBM)`** `+14.1%` pooled Brier skill (`Brier 0.0471`, `LogLoss 0.1650`) vs `IsotropicKernel` `+9.1%` vs `RothermelWind` `+8.3%` |
| **Individual Satellite Pass Variance** | Strong hits (`319 km NE of Eucla, SA +59.3%`, `Forsayth QLD +40.3%` catching 19/20 burned cells) alongside honest misses (`-6%` to `-12%` when fires stall or over-predict around sparse fronts) — all visible publicly in `Proof vs NASA` |
| **Engineering Verification** | **14/14 automated tests passing** (proper scoring, anti-copycat, quadratic Sybil, cloud voiding, 1 km Copernicus DEM ocean mask, signed `sr25519` HTTP protocol) |

---

## 4. Target Market & Go-To-Market (GTM) Strategy

*Stage disclosure: Pre-revenue hackathon MVP (0 paying B2B customers today). Phase 1 proves objective forecast skill and public UX first; commercial pricing below represents illustrative Phase-3 pilot targets.*

FireSpread uses a **Free Public Map → Paid B2B Risk API** distribution wedge:

### Layer 0: Free Citizen Map (Organic Distribution & Trust Engine)
- **Audience:** Rural residents, travelers, volunteer fire brigades, and journalists.
- **Product:** Mobile-first, zero-wallet wildfire forecast map (`https://firespread-subnet-agjc.vercel.app/`) featuring smooth organic 12h spread contours, 24h rain-relief & wind-shift (`>= 60°`) alerts, and transparent `Proof vs NASA` replay.
- **Role in GTM:** Generates organic traffic during active bushfire seasons and serves as an open, auditable accuracy log for prospective enterprise buyers.

### Illustrative Commercial API Tiers (Phase-3 Validator-Monetized Commodity)
| Customer Segment | Pain Point Solved | Product & Illustrative Pilot Pricing |
|---|---|---|
| **1. Property Insurers & Reinsurers** | Live portfolio exposure triage, catastrophe claims staging, parametric triggers | Calibrated 6–12h GeoJSON burn-probability API + historical Brier calibration reports (**\$1,500–\$8,000 / month**) |
| **2. Electric Utilities & Grid Operators** | Transmission corridor encroachment & Public Safety Power Shutoff (PSPS) timing | Corridor webhook alerts + 24h sharp wind-shift (`>= 60°`) & dry-lightning risk feeds (**\$5,000–\$25,000 / month**) |
| **3. Logistics, Forestry & Media** | Highway closure anticipation, timber asset protection, live broadcast overlays | Embeddable forecast contour tiles + alert webhooks (**\$500–\$2,500 / month**) |

### Subnet Tokenomics & Value Flywheel (dTAO Ready)
1. **Supply side (Miners):** Climate/ML researchers, Kaggle competitors, and fire-physics labs join NetUID `781` in 5 minutes ([`docs/MINING.md`](MINING.md)) to earn subnet emissions purely on objective satellite accuracy.
2. **Demand side (Validators & Enterprise):** Validators sell SLA-backed API access to the consensus forecast feed (fiat or TAO) and stake/buy subnet alpha to secure validation bandwidth and API query rights.
3. **Compounding moat:** Every satellite overpass adds open, verified out-of-sample ground truth — improving online ML miners while proving accuracy to enterprise buyers.

---

## 5. Scalability & Multi-Region Roadmap

Because **NASA FIRMS VIIRS (`NOAA-20` + `NOAA-21`)**, **Open-Meteo weather**, and **Copernicus 90m DEM** are global and keyless, FireSpread's protocol is **coordinate-agnostic**:

- **Phase 1 — Live Now (Dec 2026 – Jan 2027):** Australia summer bushfire season live on Bittensor Testnet **NetUID `781`** with 4 reference models, 1 km coastal ocean masking, 24h fire-weather outlook, and 24/7 automated sync.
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

1. **Solo-operated reference miners (no external miners yet):** All 4 miners on NetUID `781` (`UIDs 1–4`) are currently our own reference models deployed to verify end-to-end scoring and adversarial elimination. The signed `sr25519` HTTP miner server and `bt.ServeAxon` onboarding guide ([`docs/MINING.md`](MINING.md)) are live and tested, but attracting independent external miners is a post-hackathon milestone.
2. **Single validator & manual/triggered on-chain weight commits:** Multi-UID `CommitWeights` (`8740022-0007`) is verified on Testnet from our validator hotkey, while the scheduled GitHub Actions cron syncs NASA/weather data to Supabase without storing private Bittensor hotkeys in CI. Mainnet requires dedicated always-on validator infrastructure and multiple independent validators.
3. **Small evaluation window & missing fuel/vegetation maps:** Live online training currently uses a rolling 7-day NASA VIIRS window (~18–36 rounds) without Sentinel-2 NDVI/land-cover fuel maps. While `EmberML v2` leads pooled 36-round skill (`+14.1%`), individual sparse fires can still score negative (`-6%` to `-12%`) when fires stall unexpectedly.
4. **Polar satellite latency (6–12h) & cloud occlusion:** VIIRS polar overpasses occur every 6–12 hours and heavy clouds (>85%) void rounds. We mitigate this transparently via live overpass countdowns, cloud-aware voiding, and historical `Proof vs NASA` replay, with geostationary Himawari-9/GOES-18 planned for Phase 2.
5. **1 km research resolution (not a life-safety evacuation tool):** FireSpread is explicitly labeled across the UI as an experimental AI forecast for situational awareness and research — never a replacement for official fire-authority evacuation orders.
6. **Zero-budget free-tier hosting:** Phase 1 runs entirely on free tiers (Vercel Hobby, Supabase Free, GitHub Actions, keyless Open-Meteo), which can occasionally hit shared-IP rate limits on non-CI hosts (mitigated via 0.1° spatial deduplication and disk cache fallback).
