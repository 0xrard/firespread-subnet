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

1. **Unforgeable Physical Ground Truth & Signed Pre-Outcome Commitments:** Validators issue nonce-bearing challenges with a **deterministic canonical `round_id`** per `(cluster_id, t0_utc, horizon_hours)` (repeated cron runs reuse the persisted challenge and never double-register or double-settle the same overpass) and persist `sr25519`-verified pre-outcome receipts (`ValidatorReceiptStore`) strictly before the forecast deadline (`t0 + horizon - 30 min`). Post-deadline forecasts are excluded from BOTH published consensus and settlement. Every stored receipt is settled idempotently against the next real **NASA FIRMS VIIRS 375m (`NOAA-20` + `NOAA-21`) + MODIS-Aqua 1km** overpass in the **5–16 hour matching window** (6–12h target horizon) — **zero subjective LLM-as-a-judge**. Historical bootstrap passes are labeled `historical_bootstrap` with **`weight = 0.0`**.
2. **Heterogeneous Model Competition:** Independent miners run completely different modeling approaches — walk-forward ML, Rothermel-inspired anisotropic wind-slope advection, multi-source Gaussian diffusion, or neural U-Nets — over a fail-closed two-way `sr25519`-signed HTTP wire protocol (`firespread/v2`, [`docs/MINING.md`](MINING.md)).
3. **Adversarial & Anti-Gaming Resilience (hardened through four adversarial audit rounds):**
   - **Walk-Forward 4-Bin Radial Climatology Baseline & Burnable Land ROI:** Scored over ocean-masked land cells within `<= 5 km` (DEM fetched within `<= 5.5 km` of T0 hotspots; cells beyond `5.5 km` default to land outside scoring ROI) against an equal-round walk-forward 4-bin distance baseline (`0`, `1.5`, `3.0`, `5.0 km`). 2-constant persistence and uniform guesses fail the `+1%` skill gate; a pure distance-only table without weather is snapshot-dependent (`+0.039` pooled, `13/17` rounds `score > 0` on the older 17-round snapshot; `-0.011`, `0/18` on the current 18-round snapshot), so we do not claim it fails universally.
   - **Strictly Proper Linear Pooled Scoring (`0.60 Brier + 0.40 LogLoss/ln2`) + 4-Round Probation:** Linear signed loss improvement pooled across rounds ensures honest calibrated probabilities strictly outperform extreme-probability gambling. New UIDs serve a mandatory **4-round probation (`weight = 0`)** to defeat identity-reset farming, and a collapse/flat-forecast guard immediately cuts banked EMA on abrupt degradation.
   - **Continuous Cliff-Free Anti-Sybil & Soft Arrival Cluster Sharing:** Continuous strictly symmetric 5-channel similarity kernel (zero threshold cliff): exact simultaneous clones receive quadratic `1 / k²`; non-exact noisy, smooth-noise, and shrink-to-mean coalitions scale as `1 / cluster_mass^1.15`, using affine-aligned whiteness-gated `s_iid` (`std/MAD` + `|ac1|`) and core-masked high-pass `s_detail`. Soft arrival penalties beyond `200 ms` deter copycats without hard-zeroing honest remote miners. Measured after A3 & reference-miner hardening: `k=4` smooth-noise totals `0.881` (`amp=0.10`) and `0.866` (`amp=0.15`, 5-seed median `0.933`), hybrid `shrink + i.i.d.` totals `0.830–0.892`, and honest independent physics (`RothermelWind-CA`) on the 18 snapshot rounds stays at `0.971` (min `0.754`; `EmberML` `0.986`, `ISO` `1.000`) — see §6.
   - **T1 Cloud-Aware Voiding (`> 85%` or `unknown` at `T1 ± 1h`)** safely voids occluded passes and freezes EMA scores persistently via `validator_state.json`.
   - **IP-Pinned DNS Resolution (anti-rebinding):** miner endpoints are resolved and validated as public IPs once, then connected directly to the pinned IP with original `Host`/SNI and `follow_redirects=False`, so a DNS-rebinding TOCTOU cannot redirect the validator to a private address; invalid ports are rejected and remote failures are recorded explicitly as `source="missing"` with zero silent local fallback.
4. **Robust Consensus Commodity:** Validators aggregate verified miner grids via anti-Sybil cluster discounting, a non-lifting **per-cluster cap of `0.35`** (consensus-only; capped excess anchors to climatology without lifting tiny weights), and **cluster-level trust (`1 - (1 - 0.14) / n_eff_cluster²`, gated by top-2 cluster agreement)** before clipped (`<= 0.92`, including single-miner), ocean-masked **weighted-median** aggregation (defaulting to calibrated climatology during cold-start) with absent decay (`0.90×`). A lone all-ones miner reaches only `25/441` high-risk cells, `w_atk >= 0.25` only `9/441`, and `3/5/10` equal-EMA Sybil-only miners collapse to the climatology baseline (`9/441`, §6).

---

## 3. Verifiable On-Chain & Empirical Proof (December 2026)

FireSpread is **live end-to-end** on Bittensor Testnet **NetUID `781`** and continuously syncing live Australian fires via GitHub Actions (cached `validator_state.json`, `--submit` off in CI; remote miner queries only when the dedicated CI request-signing secret is configured) + Supabase + Vercel at **\$0 infrastructure cost**:

| Proof / Metric | Verified Value (100% Reproducible from Repo Artifacts) |
|---|---|
| **Testnet Subnet** | **NetUID `781`** (`FireSpread`, `StartCall = True`, `yuma_version = 3`, `commit_reveal_weights_enabled = True`, `stake_added = False`) |
| **Live Neurons Registered** | **5 neurons:** Validator (`UID 0`) + 4 reference miners (`UID 1` `8737085-0008`, `UID 2` `8739960-0007`, `UID 3` `8739965-0008`, `UID 4` `8739971-0007`) |
| **Multi-UID On-Chain Weights** | `CommitWeights` extrinsic **`8740022-0007`** (block `8740022`); `LazyStatic` (`UID 4`) zeroed to `0.0000` |
| **Reproducible Walk-Forward Benchmark (`2026-12-25T18:43:18Z` Snapshot)** | Run `python scripts/reproduce_benchmark.py` (`docs/benchmark_results.json`, 18 real chronological NASA Australia passes, strict `T1 <= next T0` zero-lookahead vs **4-bin radial walk-forward climatology** `Brier 0.0535`, `ProperLoss 0.1411`): **`EmberML-WindSlope`** (`+2.17%` pooled skill, `Brier 0.0526`, `LogLoss 0.1847`, `ProperLoss 0.1382`, `Weight 37.89%`), **`RothermelWind-CA`** (`+2.59%` pooled skill, `Brier 0.0522`, `LogLoss 0.1836`, `ProperLoss 0.1372`, `Weight 50.05%`), **`IsotropicKernel-Base`** (`+2.17%` pooled proper skill, `Brier 0.0517`, `LogLoss 0.1830`, `ProperLoss 0.1366`, `Weight 12.06%`), **`LazyStatic`** (`-239.84%`, `Weight 0.00%`); pure distance-only table without weather pooled `-0.011` (`0/18`) on this snapshot but `+0.039` (`13/17`) on the older 17-round snapshot, so it is not claimed to fail universally. Benchmark latency is replayed from the snapshot's recorded per-round `latency_ms` (not wall-clock), so repeated offline runs are byte-identical including weight. *(Multi-regime out-of-sample check: on 36 unseen Dec 22–29 Australia passes with real FRP & Sentinel-2 10m fuel under calm wind, `EmberML-WindSlope` reaches **`+2.29%`** and `RothermelWind-CA` **`+1.44%`** vs **`-6.64%`** for `IsotropicKernel-Base`; on the older 17-round humid-windy snapshot `f1ea665`, `EmberML-WindSlope` reaches **`+1.71%`** and `RothermelWind-CA` **`+1.40%`** vs `+0.26%` for `IsotropicKernel-Base`.)* |
| **Individual Satellite Pass Variance** | Strong hits alongside honest misses when sparse fires stall or shift unexpectedly — all visible publicly in `Proof vs NASA` |
| **Engineering & Security Verification** | **86/86 automated tests passing** (`NO_PROXY=127.0.0.1,localhost pytest -v`): scoring, two-way `sr25519` HTTP protocol, Round 1–4 security audit, live pipeline, Batch 1–2 physics/ML/fuel, live-ops, A3 anti-Sybil, Point 2 miner OOD/skill, and post-review CI/state/hotkey/Docker regressions + illustrative 12-seed adversarial sim (`scripts/adversarial_sim.py` → `docs/adversarial_results.json`, `EmberML 56.03%`, `RothermelWind 41.04%`, both `ACMult = 1.000`) |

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

Because **NASA FIRMS VIIRS (`NOAA-20` + `NOAA-21`) + MODIS-Aqua**, **Open-Meteo weather (incl. VPD & 0–7cm soil moisture)**, **Copernicus 90m DEM**, and **Esri/Impact Observatory Sentinel-2 10m Land Cover** are global and keyless, FireSpread's protocol is **coordinate-agnostic**:

- **Phase 1 — Live Now (Dec 2026 – Jan 2027):** Australia summer bushfire season live on Bittensor Testnet **NetUID `781`** with 4 reference models, 1 km coastal ocean masking within `<= 5.5 km` of active hotspots (`10 m` land fallback beyond `5.5 km` or if elevation fetch fails), Sentinel-2 10m Land Cover fuel grids, Open-Meteo VPD + 0–7cm soil moisture, 24h fire-weather outlook, and 24/7 automated NASA/Supabase sync.
- **Phase 2 — Multi-Region & Higher Frequency (Q2–Q3 2027):**
  - Expand bounding boxes to **Indonesia (Sumatra/Kalimantan peatland fires + smoke plume)**, **Western North America (US/Canada)**, and **Mediterranean Europe** so the subnet runs active fire challenges year-round across both hemispheres.
  - Add geostationary satellite ingestion (**Himawari-9** for APAC, **GOES-18** for Americas) alongside VIIRS to shrink detection cadence from 6–12h down to 15–30 minutes.
  - Upgrade static annual Sentinel-2 land-cover fuel load to **dynamic live Sentinel-2 NDVI / near-real-time fuel-moisture imagery** so deep-learning miners can track weekly vegetation curing and drought stress.
- **Phase 3 — Commercial Mainnet Launch (Q4 2027):**
  - Transition from single Testnet validator to decentralized multi-validator consensus with external third-party miners.
  - Launch metered GeoJSON/Webhook Enterprise API gateway for pilot insurers and utilities.

---

## 6. Honest Current Limitations (What Is *Not* Solved Yet)

We state our exact current constraints upfront rather than hiding them:

1. **Solo-operated reference miners (no external miners onboarded yet):** All 4 miners on NetUID `781` (`UIDs 1–4`) are currently our own lightweight reference models deployed to verify end-to-end scoring and adversarial elimination. Dynamic metagraph discovery (`--discover-axons`, default ON in cron, excluding UID `0`), explicit `source="missing"` records with zero local fallback, and the hardened `firespread/v2` signed HTTP miner server ([`docs/MINING.md`](MINING.md)) are implemented and regression-tested, while onboarding independent third-party miners is a post-hackathon milestone.
2. **Single validator & triggered on-chain weight commits:** Multi-UID `CommitWeights` (`8740022-0007`) is verified on Testnet from our validator hotkey, while the scheduled GitHub Actions cron syncs NASA/weather data and persists `validator_state.json` without storing the weight-submitting validator hotkey (`--submit` stays OFF in CI). Remote miner queries run only when the dedicated CI request-signing secret is configured and miners allowlist that hotkey. Mainnet requires dedicated always-on validator infrastructure and multiple independent validators.
3. **Lightweight reference models, small evaluation window & static annual land-cover fuel:** Live online training currently uses a rolling 7-day NASA VIIRS + MODIS-Aqua window (18 verified rounds in the `2026-12-25T18:43:18Z` snapshot, which predates live `fuel_grid`/VPD/soil fields). While live challenges now include keyless **Sentinel-2 10m Land Cover** resampled to 1 km, it is an annual static land-cover fuel map rather than dynamic live NDVI/fuel-moisture imagery. Against our hardened **4-bin radial walk-forward climatology** (`ProperLoss 0.1411`), both upgraded weather-aware reference miners now clear the `+1.0%` skill gate across all 3 real Australia NASA datasets (`N = 71` passes: `+2.17% / +2.29% / +1.71%` for `EmberML-WindSlope` and `+2.59% / +1.44% / +1.40%` for `RothermelWind-CA`, vs `+2.17% / -6.64% / +0.26%` for `IsotropicKernel-Base`) — showing consistent positive skill over a hard baseline while leaving meaningful room for richer dynamic fuel-moisture imagery and external deep-learning miners.
4. **Polar satellite latency (6–12h target; 5–16h overpass matching window) & cloud occlusion:** VIIRS + MODIS-Aqua polar overpasses arrive 5–16 hours apart (the UI's `Next NASA pass` badge is an approximate `~6h` multi-satellite estimate), and rounds with `> 85%` cloud cover or `cloud_data_status="unknown"` at `T1 ± 1h` are voided (freezing EMA persistently). Geostationary Himawari-9/GOES-18 integration is planned for Phase 2.
5. **1 km research resolution & elevation fail-open fallback (not a life-safety evacuation tool):** FireSpread is explicitly labeled across the UI as an experimental AI forecast for situational awareness and research — never a replacement for official fire-authority evacuation orders. If the Open-Meteo Elevation API fails completely, cells fall back to `10.0 m` generic land (fail-open to burnable land rather than masking land as ocean).
6. **Measured adversarial residuals (post-Round-4 + A3 & reference-miner hardening):** a `k=4` smooth-noise clone coalition totals `0.881` at amplitude `0.10` (`k=8`: `0.752`) and `0.866` at amplitude `0.15` (`k=8`: `0.868`; 5-seed median `0.933`, worst tested seed `1.132`; down from `1.263`), while hybrid `shrink + i.i.d.` coalitions (`±0.02..±0.04`) drop from `1.221–1.618` to `0.830–0.892`. Honest independent physics (`RothermelWind-CA`) on the 18 snapshot rounds stays at `0.971` stagger / `0.971` simultaneous (min `0.754`, up from `0.535 / 0.614`), while targeted sparse hybrids (`shrink + active-cells-only noise`) can still sit slightly above `1.0` (`~1.16`). With no honest weighted miner present, `3/5/10` equal-EMA Sybil miners collapse to the climatology baseline (`9/441` high-risk cells); very unevenly weighted honest miners still shrink toward the baseline. Reference-miner walk-forward skill now clears `+1.0%` across all 3 real Australia NASA datasets (`+1.4%` to `+2.6%`, vs `-0.3%` to `-3.8%` prior to upgrade on the unseen/older datasets), though the models remain lightweight solo references. The committed snapshot is a historical artifact dated `2026-12-25T18:43:18Z`; its leaderboard uses the current format (`avg_skill_vs_static = 0.0`, bootstrap skill as `diagnostic_bootstrap_skill`) with historical EMA/weight values retained.
7. **Zero-budget free-tier hosting & best-effort CI cadence:** Phase 1 runs entirely on free tiers (Vercel Hobby, Supabase Free, GitHub Actions, keyless Open-Meteo/Sentinel-2). Free-tier GitHub Actions scheduled runs (`17 */2 * * *`) are best-effort and can be delayed/throttled by GitHub queue load to ~4–8h intervals (still aligned with 3–6h polar satellite overpasses, while settlement remains idempotent). To prevent silent false-green runs, CI passes `--require-supabase` and performs a post-sync read-back check verifying `subnet_status.updated_at` and row counts in `$GITHUB_STEP_SUMMARY`. Shared-IP weather rate limits on non-CI hosts are mitigated via 0.1° spatial deduplication and bounded `<= 12h` / `<= 1.5°` disk cache fallback.
