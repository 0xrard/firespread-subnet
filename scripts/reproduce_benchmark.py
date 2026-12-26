#!/usr/bin/env python3
"""Reproducible offline walk-forward benchmark on committed real Australia NASA FIRMS VIIRS passes (§4 #3).

Evaluates all 4 reference miners strictly chronologically against the calibrated empirical
climatology baseline (A1) using linear pooled strictly proper scoring (A2) and ocean-masked ROI (B-12).
Saves exact verifiable output to `docs/benchmark_results.json` so every number in README & PITCH is reproducible.

Determinism (D1): forecast latency/arrival are NOT wall-clock here. Each miner's
``latency_ms`` is replayed from the value recorded for that (round, uid) in the
committed snapshot's ``miner_scores`` (fixed fallback below if a record is
missing), so repeated offline runs produce byte-identical output, weight included.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from firespread.config import GRID_SIZE
from firespread.miners import (
    CalibratedSpatioMLMiner,
    IsotropicDiffusionMiner,
    LazyStaticMiner,
    WindSlopePhysicsMiner,
)
from firespread.protocol import FireChallenge, WeatherContext, format_utc_z

# Fixed fallback only if a (round, uid) has no recorded latency in the snapshot.
FALLBACK_LATENCY_MS = 10.0
from firespread.scoring import (
    brier_and_logloss,
    compute_burnable_roi_mask,
    compute_climatology_baseline,
    fit_climatology_rates,
    settle_round,
)


def main() -> None:
    snap_path = ROOT / "web" / "public" / "data" / "firespread_snapshot.json"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    rounds = sorted(snap["verified_rounds"], key=lambda x: x["t0_utc"])  # Strict chronological order
    # D1: recorded per-(round, uid) latency from the committed artifact itself.
    recorded_latency_ms = {
        (r["round_id"], int(ms["uid"])): float(ms["latency_ms"])
        for r in snap["verified_rounds"]
        for ms in r.get("miner_scores", [])
        if ms.get("latency_ms") is not None
    }

    miners = [
        CalibratedSpatioMLMiner(1, "hk_ml"),
        WindSlopePhysicsMiner(2, "hk_phys"),
        IsotropicDiffusionMiner(3, "hk_iso"),
        LazyStaticMiner(4, "hk_lazy"),
    ]
    ml_miner = miners[0]

    past_ch: list[FireChallenge] = []
    past_gt: list[list[list[float]]] = []
    past_t0: list[list[list[float]]] = []

    ema: dict[int, float] = {}
    pooled: dict[int, dict[str, float]] = {}
    counts: dict[int, int] = {}

    briers_by_uid: dict[int, list[float]] = {m.uid: [] for m in miners}
    loglosses_by_uid: dict[int, list[float]] = {m.uid: [] for m in miners}
    propers_by_uid: dict[int, list[float]] = {m.uid: [] for m in miners}
    base_propers: list[float] = []
    base_briers: list[float] = []
    valid_rounds = 0
    voided_rounds = 0

    for r in rounds:
        wx_d = r["weather"]
        wx = WeatherContext(
            temp_c=float(wx_d["temp_c"]),
            rh_pct=float(wx_d["rh_pct"]),
            wind_speed_kmh=float(wx_d["wind_speed_kmh"]),
            wind_to_deg=float(wx_d["wind_to_deg"]),
            ux=float(wx_d["ux"]),
            uy=float(wx_d["uy"]),
            cloud_cover_pct=float(wx_d["cloud_cover_pct"]),
            precip_mm=float(wx_d.get("precip_mm", 0.0)),
            antecedent_rain_72h_mm=float(wx_d.get("antecedent_rain_72h_mm", 0.0)),
        )
        g0 = r["fire_grid_t0"]
        g1 = r["ground_truth_grid_t1"]
        ch = FireChallenge(
            round_id=r["round_id"],
            cluster_id=r["cluster_id"],
            region=r["region"],
            center_lat=float(r["center_lat"]),
            center_lon=float(r["center_lon"]),
            t0_utc=r["t0_utc"],
            horizon_hours=float(r["horizon_hours"]),
            grid_size=GRID_SIZE,
            cell_size_km=1.0,
            fire_grid_t0=g0,
            frp_grid_t0=[[50.0 if v > 0 else 0.0 for v in row] for row in g0],
            elevation_grid=[[25.0] * GRID_SIZE for _ in range(GRID_SIZE)],
            weather=wx,
            location_name=r.get("location_name", r["region"]),
        )

        # Strict zero-lookahead fit: only rounds whose T1 <= current T0
        ch_t0_dt = datetime.fromisoformat(ch.t0_utc.replace("Z", "+00:00"))
        eligible_ch, eligible_gt, eligible_t0 = [], [], []
        for pch, pgt, pt0g in zip(past_ch, past_gt, past_t0):
            pt1 = datetime.fromisoformat(pch.t0_utc.replace("Z", "+00:00")) + timedelta(hours=pch.horizon_hours)
            if pt1 <= ch_t0_dt:
                eligible_ch.append(pch)
                eligible_gt.append(pgt)
                eligible_t0.append(pt0g)
        if len(eligible_ch) >= 4:
            ml_miner.fit_from_history(eligible_ch, eligible_gt)

        clim_rates = fit_climatology_rates(eligible_t0, eligible_gt) if len(eligible_t0) >= 3 else None
        fcs = [m.forecast(ch) for m in miners]
        for fc in fcs:
            # D1: replace wall-clock latency/arrival/submission time with the
            # recorded snapshot values so settlement is fully deterministic.
            fc.latency_ms = recorded_latency_ms.get((r["round_id"], fc.uid), FALLBACK_LATENCY_MS)
            fc.arrival_ms = fc.latency_ms
            fc.submitted_at_utc = format_utc_z(r["t0_utc"])
        settlement, ema = settle_round(
            ch,
            fcs,
            g1,
            r["t1_utc"],
            ema,
            distance_rates=clim_rates,
            pooled_stats=pooled,
            miner_round_counts=counts,
        )
        if settlement.voided:
            voided_rounds += 1
            continue

        valid_rounds += 1
        roi = compute_burnable_roi_mask(g0, ch.elevation_grid)
        y = np.asarray(g1, dtype=float)[roi]
        base_vec = compute_climatology_baseline(g0, ch.elevation_grid, clim_rates)[roi]
        bb, _, bp = brier_and_logloss(base_vec, y)
        base_briers.append(bb)
        base_propers.append(bp)

        for ms in settlement.miner_scores:
            briers_by_uid[ms.uid].append(ms.brier_score)
            loglosses_by_uid[ms.uid].append(ms.log_loss)
            propers_by_uid[ms.uid].append(ms.proper_loss)

        past_ch.append(ch)
        past_gt.append(g1)
        past_t0.append(g0)

    total_ema = sum(max(0.0, ema.get(m.uid, 0.0)) for m in miners)
    results = []
    for m in miners:
        ps = pooled.get(m.uid, {})
        pooled_skill = ps.get("proper_gain_sum", 0.0) / max(ps.get("base_proper_sum", 1e-9), 1e-9)
        norm_w = (max(0.0, ema.get(m.uid, 0.0)) / total_ema) if total_ema > 1e-12 else 0.0
        results.append(
            {
                "uid": m.uid,
                "miner_name": m.miner_name,
                "model_family": m.model_family,
                "rounds": len(briers_by_uid[m.uid]),
                "avg_brier": round(float(np.mean(briers_by_uid[m.uid])), 5),
                "avg_log_loss": round(float(np.mean(loglosses_by_uid[m.uid])), 5),
                "avg_proper_loss": round(float(np.mean(propers_by_uid[m.uid])), 5),
                "pooled_skill_vs_climatology": round(float(pooled_skill), 4),
                "normalized_weight": round(float(norm_w), 4),
            }
        )
    results.sort(key=lambda x: x["avg_proper_loss"])

    raw_gen = str(snap.get("generated_at_utc", ""))
    norm_gen = format_utc_z(raw_gen) if raw_gen else ""

    summary = {
        "source_artifact": "web/public/data/firespread_snapshot.json",
        "snapshot_generated_at_utc": norm_gen,
        "latency_mode": "recorded_snapshot_latency_ms",
        "valid_rounds": valid_rounds,
        "voided_rounds": voided_rounds,
        "climatology_baseline_avg_brier": round(float(np.mean(base_briers)), 5),
        "climatology_baseline_avg_proper_loss": round(float(np.mean(base_propers)), 5),
        "miners": results,
    }
    out = ROOT / "docs" / "benchmark_results.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"=== REPRODUCIBLE WALK-FORWARD BENCHMARK ({valid_rounds} real NASA VIIRS rounds, {voided_rounds} voided) ===")
    print(f"  Calibrated Climatology Baseline: Brier={summary['climatology_baseline_avg_brier']:.4f} | ProperLoss={summary['climatology_baseline_avg_proper_loss']:.4f}")
    for row in results:
        print(
            f"  UID {row['uid']} | {row['miner_name']:22s} | Brier={row['avg_brier']:.4f} | "
            f"LogLoss={row['avg_log_loss']:.4f} | Proper={row['avg_proper_loss']:.4f} | "
            f"Skill={row['pooled_skill_vs_climatology']:+.2%} | Weight={row['normalized_weight']:.2%}"
        )
    print(f"\nSaved reproducible artifact to {out}")


if __name__ == "__main__":
    main()
