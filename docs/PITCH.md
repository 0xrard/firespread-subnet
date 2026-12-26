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

## 3. Live Traction & Verified On-Chain Proof (December 2026)

FireSpread is **already live end-to-end** on Bittensor Testnet **NetUID `781`** and continuously syncing live Australian fires via GitHub Actions + Supabase + Vercel at **\$0 infrastructure cost**:

| On-Chain Proof / Metric | Verified Live Value |
|---|---|
| **Testnet Subnet** | **NetUID `781`** (`FireSpread`, `StartCall = True`, `yuma_version = 3`, `commit_reveal_weights_enabled = True`) |
| **Live Neurons Registered** | **5 neurons:** Validator (`UID 0`) + 4 miners (`UID 1` `8737085-0008`, `UID 2` `8739960-0007`, `UID 3` `8739965-0008`, `UID 4` `8739971-0007`) |
| **Multi-UID On-Chain Weights** | `CommitWeights` extrinsic **`8740022-0007`** (block `8740022`); `LazyStatic` (`UID 4`) zeroed to `0.0000` |
| **Verified NASA Satellite Skill** | Top miners beat static persistence by **+21% to +25% pooled Brier Skill** across live Australia overpasses |
| **Real Overnight Satellite Hits** | `319 km NE of Eucla, SA` (**+59.3%** skill, 6/7 cells caught), `Forsayth, QLD` (**+40.3%** skill, 19/20 cells caught including 10/11 new spread cells), `Nannup, WA` (11/12 cells caught including 7/8 new spread cells) |
| **Engineering Verification** | **14/14 automated tests passing** (proper scoring, anti-copycat, quadratic Sybil, cloud voiding, 1 km Copernicus DEM ocean mask, signed `sr25519` HTTP protocol) |

---

## 4. Target Market & Go-To-Market (GTM) Strategy

FireSpread uses a **Free Public Map → Paid B2B Risk API** distribution wedge:

### Layer 0: Free Citizen Map (Organic Distribution & Trust Engine)
- **Audience:** Rural residents, travelers, volunteer fire brigades, and journalists.
- **Product:** Mobile-first, zero-wallet Google-Maps-style wildfire forecast map (`https://firespread-subnet-agjc.vercel.app/`) featuring smooth organic 12h spread contours, 24h rain-relief & wind-shift (`>= 60°`) alerts, and transparent `Proof vs NASA` replay.
- **Role in GTM:** Generates high-intent organic traffic during active bushfire seasons and serves as a live, auditable accuracy track record for enterprise buyers.

### Paid Commercial API Tiers (Validator-Monetized Commodity)
| Customer Segment | Pain Point Solved | Product & Pricing Model |
|---|---|---|
| **1. Property Insurers & Reinsurers** | Live portfolio exposure triage, catastrophe claims staging, parametric triggers | Calibrated 6–12h GeoJSON burn-probability API + historical Brier calibration reports (**\$1,500–\$8,000 / month**) |
| **2. Electric Utilities & Grid Operators** | Transmission corridor encroachment & Public Safety Power Shutoff (PSPS) timing | Corridor webhook alerts + 24h sharp wind-shift (`>= 60°`) & dry-lightning risk feeds (**\$5,000–\$25,000 / month**) |
| **3. Logistics, Forestry & Media** | Highway closure anticipation, timber asset protection, live broadcast overlays | Embeddable forecast contour tiles + alert webhooks (**\$500–\$2,500 / month**) |

### Subnet Tokenomics & Value Flywheel (dTAO Ready)
1. **Supply side (Miners):** Climate/ML researchers, Kaggle competitors, and fire-physics labs join NetUID `781` in 5 minutes ([`docs/MINING.md`](MINING.md)) to earn subnet emissions purely on objective satellite accuracy.
2. **Demand side (Validators & Enterprise):** Validators sell high-SLA API access to the consensus forecast feed (fiat or TAO) and stake/buy subnet alpha to secure validation bandwidth and API query rights.
3. **Compounding moat:** Every satellite overpass adds open, verified out-of-sample ground truth — improving online ML miners while proving accuracy to enterprise buyers.

---

## 5. Scalability & Multi-Region Roadmap

Because **NASA FIRMS VIIRS (`NOAA-20` + `NOAA-21`)**, **Open-Meteo weather**, and **Copernicus 90m DEM** are global and keyless, FireSpread's protocol is **100% coordinate-agnostic**:

- **Phase 1 — Live Now (Dec 2026 – Jan 2027):** Australia summer bushfire season live on Bittensor Testnet **NetUID `781`** with 4 competing models, 1 km coastal ocean masking, 24h fire-weather outlook, and 24/7 automated sync.
- **Phase 2 — Multi-Region & Higher Frequency (Q2–Q3 2027):**
  - Expand bounding boxes to **Western North America (US/Canada)**, **Mediterranean Europe**, and **Southeast Asia (peatland fires)** ahead of Northern Hemisphere fire season.
  - Add geostationary satellite ingestion (**Himawari-9** for APAC, **GOES-18** for Americas) alongside VIIRS to shrink detection cadence from 6–12h down to 15–30 minutes.
  - Enrich challenge context with **Sentinel-2 NDVI / fuel moisture** layers so deep-learning miners can sharply separate from simple baselines.
- **Phase 3 — Commercial Mainnet Launch (Q4 2027):**
  - Transition from single Testnet validator to decentralized multi-validator consensus.
  - Launch metered GeoJSON/Webhook Enterprise API gateway for pilot insurers and utilities.

---

## 6. Honest Limitations & Current Mitigations

We deliberately design around physical and operational constraints rather than hiding them:

- **Not a life-safety evacuation system:** At 1 km resolution, FireSpread is explicitly labeled as an experimental AI forecast for research and situational awareness; users are always directed to official state fire authorities.
- **Polar satellite overpass cadence (6–12h) & cloud occlusion:** Mitigated via live overpass countdowns, transparent historical `Proof vs NASA` verification, automatic cloud-cover voiding (`> 85%`), and planned Phase-2 Himawari/GOES geostationary fusion.
- **Single-validator Testnet bootstrap:** All cryptographic `sr25519` authentication, `bt.ServeAxon` discovery, and multi-UID `CommitWeights` are implemented and verified today; decentralizing validator stake is the natural next step for Mainnet.
