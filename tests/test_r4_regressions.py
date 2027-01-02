"""Round-4 regression tests: A3 smooth-noise/detail channel, A5 Sybil-only
consensus + honest unequal-weight consensus, A1 gate on the current snapshot.

All offline, synthetic/snapshot inputs only; no network, no chain.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from firespread.miners import (
    CalibratedSpatioMLMiner,
    IsotropicDiffusionMiner,
    WindSlopePhysicsMiner,
)
from firespread.protocol import FireChallenge, MinerForecast, WeatherContext
from firespread.scoring import (
    build_consensus_grid,
    compute_anti_copy_multipliers,
    compute_burnable_roi_mask,
    compute_climatology_baseline,
    settle_round,
)

ISO = IsotropicDiffusionMiner(3, "hk_iso")
ML = CalibratedSpatioMLMiner(1, "hk_ml")
PHYS = WindSlopePhysicsMiner(2, "hk_phys")


def _synthetic_challenge():
    g0 = [[0.0] * 21 for _ in range(21)]
    frp = [[0.0] * 21 for _ in range(21)]
    elev = [[120.0 + 3 * x + 2 * y for x in range(21)] for y in range(21)]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            g0[10 + dy][10 + dx] = 1.0
            frp[10 + dy][10 + dx] = 85.0
    wx = WeatherContext(37, 18, 28, 65, 25.4, 11.8, 10)
    ch = FireChallenge(
        "T", "c", "AU", -30, 140, "2026-12-24T06:00:00+00:00", 12, 21, 1.0,
        g0, frp, elev, wx, 9, 85,
    )
    return ch, g0, elev


def _smooth_noise(seed: int, amp: float) -> np.ndarray:
    """Low-frequency random field (the round-3 smooth-noise attack shape)."""
    small = np.random.default_rng(seed).normal(size=(5, 5))
    yy, xx = np.mgrid[0:21, 0:21]
    field = np.zeros((21, 21))
    for i in range(5):
        for j in range(5):
            field += small[i, j] * np.exp(-(((yy - i * 5) ** 2 + (xx - j * 5) ** 2) / (2 * 4.0**2)))
    return amp * field / np.max(np.abs(field))


def _fc(uid: int, grid, arr: float = 50.0) -> MinerForecast:
    return MinerForecast(
        uid, f"hk{uid}", f"m{uid}", "x", "T", np.asarray(grid, float).tolist(),
        50.0, "2026-12-24T06:00:00+00:00", arrival_ms=arr,
    )


def _total(vecs, base, arrivals=None) -> float:
    arr = arrivals or [50.0 + 30.0 * i for i in range(len(vecs))]
    mults = compute_anti_copy_multipliers(vecs, arr, baseline_vector=base, arrival_times_ms=arr)
    return sum(m for m, _, _ in mults)


def test_r4_a3_smooth_noise_coalition_near_one_without_over_penalty():
    ch, g0, elev = _synthetic_challenge()
    roi = compute_burnable_roi_mask(g0, elev)
    base = compute_climatology_baseline(g0, elev)[roi]
    iso_grid = np.array(ISO.predict_grid(ch), float)
    v = iso_grid[roi]

    # Smooth-noise amp 0.10, k=4: was total multiplier 1.478, now ~1 (one miner).
    smooth4 = [np.clip(iso_grid + _smooth_noise(50 + i, 0.10), 0, 1)[roi] for i in range(4)]
    assert _total(smooth4, base) <= 1.05
    # Other seeds / bases / k=8 stay near 1, not scaling with k.
    for seed0 in (7, 123, 999):
        vecs = [np.clip(iso_grid + _smooth_noise(seed0 + i, 0.10), 0, 1)[roi] for i in range(4)]
        assert _total(vecs, base) <= 1.10
    ml_grid = np.array(ML.predict_grid(ch), float)
    assert _total([np.clip(ml_grid + _smooth_noise(50 + i, 0.10), 0, 1)[roi] for i in range(4)], base) <= 1.10
    smooth8 = [np.clip(iso_grid + _smooth_noise(50 + i, 0.10), 0, 1)[roi] for i in range(8)]
    assert _total(smooth8, base) <= 1.05

    # No return of over-penalty: shrink stays <= 0.87, ordinary iid clones near ~0.81-1.09,
    # exact clones keep strict 1/k^2 total.
    mu = float(v.mean())
    assert _total([np.clip(mu + a * (v - mu), 0, 1) for a in (1.0, 0.85, 0.7, 0.55)], base) <= 0.87
    iid4 = [np.clip(v + np.random.default_rng(50 + i).uniform(-0.04, 0.04, len(v)), 0, 1) for i in range(4)]
    assert 0.75 <= _total(iid4, base) <= 1.10
    assert abs(_total([v.copy() for _ in range(4)], base, [50, 80, 110, 140]) - 0.25) < 1e-9


def _snapshot_rounds():
    path = Path(__file__).resolve().parent.parent / "data" / "firespread_snapshot.json"
    rounds = [r for r in json.load(open(path))["verified_rounds"] if not r["voided"]]
    assert len(rounds) >= 10
    return rounds


def _round_challenge(r):
    wx = WeatherContext(35, 20, 20, 90, 20, 0, 10)
    return FireChallenge(
        r["round_id"], "c", "AU", -30, 140, "2026-12-24T00:00:00+00:00",
        r["horizon_hours"], 21, 1.0, r["fire_grid_t0"],
        [[0.0] * 21 for _ in range(21)], [[100.0] * 21 for _ in range(21)], wx,
    )


def test_r4_a3_independent_physics_not_false_flagged_on_snapshot():
    """Physics arriving after iso/ML keeps a healthy multiplier (no hard-zero,
    no late-arrival punishment, and no s_iid false-positive on spatially structured diffs)."""
    rounds = _snapshot_rounds()
    for arrivals, floor in (((50, 300, 600), 0.85), ((50, 50, 50), 0.85)):
        ac_phys = []
        for r in rounds:
            ch = _round_challenge(r)
            roi = compute_burnable_roi_mask(ch.fire_grid_t0, ch.elevation_grid)
            base = compute_climatology_baseline(ch.fire_grid_t0, ch.elevation_grid)[roi]
            vecs = [np.array(m.predict_grid(ch), float)[roi] for m in (ISO, ML, PHYS)]
            mults = compute_anti_copy_multipliers(
                vecs, list(arrivals), baseline_vector=base, arrival_times_ms=list(arrivals)
            )
            ac_phys.append(mults[2][0])
        assert float(np.mean(ac_phys)) >= floor
        assert min(ac_phys) >= 0.70


def _consensus(fcs, weights, g0, elev):
    return np.array(build_consensus_grid(fcs, weights, fire_grid_t0=g0, elevation_grid=elev))


def test_r4_a5_sybil_only_consensus_stays_at_baseline():
    ch, g0, elev = _synthetic_challenge()
    base = compute_climatology_baseline(g0, elev)
    base_hr = int((base >= 0.18).sum())
    ml_grid = np.array(ML.predict_grid(ch), float)
    iso_grid = np.array(ISO.predict_grid(ch), float)
    phys_grid = np.array(PHYS.predict_grid(ch), float)
    honest = [_fc(1, ml_grid), _fc(2, phys_grid), _fc(3, iso_grid)]
    all_one = lambda uid: _fc(uid, np.ones((21, 21)))  # noqa: E731

    # Sybil-only (no honest miner present): was 441/441, now baseline.
    for k in (3, 5, 10):
        cons = _consensus([all_one(9 + i) for i in range(k)], {9 + i: 1 for i in range(k)}, g0, elev)
        assert int((cons >= 0.18).sum()) <= base_hr
        assert np.allclose(cons, base, atol=5e-5)

    # No regression: lone all-ones, dominant attacker, 3 Sybil + 2 honest, newcomer.
    assert int((_consensus([all_one(9)], {9: 1}, g0, elev) >= 0.18).sum()) <= 25
    for w_atk in (0.25, 0.5, 0.9, 0.99):
        cons = _consensus([honest[0], all_one(9)], {1: 1 - w_atk, 9: w_atk}, g0, elev)
        assert int((cons >= 0.18).sum()) <= base_hr
    cons = _consensus(
        [honest[0], honest[2]] + [all_one(9 + i) for i in range(3)],
        {1: 1, 3: 1, 9: 1, 10: 1, 11: 1}, g0, elev,
    )
    assert int((cons >= 0.18).sum()) <= 17
    cons = _consensus([honest[0], all_one(9)], {1: 1, 9: 0}, g0, elev)
    assert int((cons >= 0.18).sum()) <= base_hr + 8  # newcomer weight 0 contributes nothing


def test_r4_a5_honest_unequal_weights_move_consensus_off_baseline():
    ch, g0, elev = _synthetic_challenge()
    base = compute_climatology_baseline(g0, elev)
    honest = [
        _fc(1, np.array(ML.predict_grid(ch), float)),
        _fc(2, np.array(PHYS.predict_grid(ch), float)),
        _fc(3, np.array(ISO.predict_grid(ch), float)),
    ]
    # Unequal reputation 0.6/0.3/0.1 was exactly baseline; now miners move the map.
    cons = _consensus(honest, {1: 0.6, 2: 0.3, 3: 0.1}, g0, elev)
    assert not np.allclose(cons, base, atol=5e-5)
    assert float(np.abs(cons - base).mean()) > 0.002
    # Equal-weight honest trio still drives the map (positive control).
    cons_eq = _consensus(honest, {1: 1, 2: 1, 3: 1}, g0, elev)
    assert float(np.abs(cons_eq - base).mean()) > 0.002
    assert int((cons_eq >= 0.18).sum()) <= 30


def test_r4_a1_gate_rejects_distbin_climatology_and_copy_baseline_on_snapshot():
    """Distance-bin table, 2-constant climatology and copying the baseline earn
    zero on the current snapshot (pooled skill below the +1% gate)."""
    rounds = _snapshot_rounds()

    def dist_grid(g0):
        fire = np.argwhere(np.asarray(g0, float) > 0)
        return np.array(
            [[min(math.hypot(x - fx, y - fy) for fy, fx in fire) for x in range(21)] for y in range(21)]
        )

    strategies = {
        "distbin": lambda g0, ch: np.where(
            dist_grid(g0) == 0, 0.341,
            np.where(dist_grid(g0) <= 1.5, 0.265, np.where(dist_grid(g0) <= 3, 0.029, 0.0034)),
        ),
        "clim2": lambda g0, ch: np.where(np.asarray(g0, float) > 0, 0.30, 0.04),
        "copy_baseline": lambda g0, ch: compute_climatology_baseline(ch.fire_grid_t0, ch.elevation_grid),
    }
    for name, fn in strategies.items():
        ema, pooled, counts, scores = {}, {}, {}, []
        for r in rounds:
            ch = _round_challenge(r)
            f = _fc(1, fn(r["fire_grid_t0"], ch))
            f.round_id = r["round_id"]
            s, ema = settle_round(
                ch, [f], r["ground_truth_grid_t1"], "2026-12-24T18:00:00+00:00",
                ema, pooled_stats=pooled, miner_round_counts=counts, expected_uids=[1],
            )
            scores.append(s.miner_scores[0].final_round_score)
        pooled_skill = pooled[1]["proper_gain_sum"] / pooled[1]["base_proper_sum"]
        assert pooled_skill < 0.01, f"{name} pooled skill {pooled_skill} passed gate"
        assert sum(x > 0 for x in scores) == 0, f"{name} earned score>0"
        assert ema[1] == 0.0, f"{name} earned EMA"


def test_r4_leaderboard_persists_brier_and_tiebreaks_zero_weights(tmp_path):
    """avg_brier must persist via pooled_stats on idle cron runs, and 0%-weight miners tie-break by skill."""
    from datetime import datetime, timedelta, timezone
    from firespread.data.firms import FireCluster, FireDetection, SatellitePass
    from firespread.validator import FireSpreadValidator
    import firespread.validator as val_mod

    rounds = _snapshot_rounds()
    ch0 = _round_challenge(rounds[0])
    gt0 = rounds[0]["ground_truth_grid_t1"]

    pooled: dict[int, dict[str, float]] = {}
    counts: dict[int, int] = {}
    ema: dict[int, float] = {}
    f_ok = _fc(1, np.asarray(WindSlopePhysicsMiner(1, "hk1").predict_grid(ch0)))
    f_ok.round_id = ch0.round_id
    f_bad = _fc(4, np.asarray(ch0.fire_grid_t0, dtype=float))  # lazy static adversary
    f_bad.round_id = ch0.round_id
    _, ema = settle_round(
        ch0, [f_ok, f_bad], gt0, "2026-12-25T18:00:00Z",
        ema, pooled_stats=pooled, miner_round_counts=counts, expected_uids=[1, 4],
    )
    assert pooled[1]["brier_count"] == 1.0 and pooled[1]["brier_sum"] > 0.0
    assert pooled[4]["brier_count"] == 1.0 and pooled[4]["brier_sum"] > 0.0

    # Persist into state_file, then run an idle cycle with 0 newly settled live rounds
    state_file = tmp_path / "state.json"
    val = FireSpreadValidator(state_path=state_file)
    val.pooled_stats = pooled
    val.miner_round_counts = counts
    val.ema_scores = {1: 0.0, 4: 0.0}
    val._sync_state_to_store()

    # Reload into fresh validator instance (simulating next GitHub Actions cron run)
    val2 = FireSpreadValidator(state_path=state_file)
    t0 = datetime(2026, 12, 27, 2, 0, tzinfo=timezone.utc)
    dets0 = [FireDetection(satellite="NOAA-20", lat=-25.0 + 0.004 * i, lon=135.0 + 0.004 * i, dt=t0, frp=45.0, confidence="n", daynight="D") for i in range(5)]
    cl = FireCluster(
        cluster_id="AU-IDLE-1", region="Northern Territory", center_lat=-25.0, center_lon=135.0,
        passes=[SatellitePass(dt=t0, detections=dets0)], total_detections=5, max_frp=45.0, spread_km=1.0, latest_dt=t0,
    )
    wx_h = {"temp": 34.0, "rh": 22.0, "wspd": 18.0, "wdir": 90.0, "cloud": 5.0, "precip": 0.0}
    wx_series = {t0 + timedelta(hours=h): wx_h for h in range(-2, 26)}

    orig = (val_mod.fetch_firms_detections, val_mod.extract_fire_clusters, val_mod.fetch_weather_batch, val_mod.fetch_elevation_grid, val_mod.fetch_fuel_grid, val_mod.resolve_location_name)
    val_mod.fetch_firms_detections = lambda *a, **kw: dets0
    val_mod.extract_fire_clusters = lambda *a, **kw: [cl]
    val_mod.fetch_weather_batch = lambda coords, *a, **kw: {(round(lat, 3), round(lon, 3)): wx_series for lat, lon in coords}
    val_mod.fetch_elevation_grid = lambda *a, **kw: [[10.0] * 21 for _ in range(21)]
    val_mod.fetch_fuel_grid = lambda *a, **kw: None
    val_mod.resolve_location_name = lambda *a, **kw: "Alice Springs, NT"
    try:
        out = val2.run_live_cycle(max_clusters=1, submit_on_chain=False, allow_historical_bootstrap=False)
    finally:
        val_mod.fetch_firms_detections, val_mod.extract_fire_clusters, val_mod.fetch_weather_batch, val_mod.fetch_elevation_grid, val_mod.fetch_fuel_grid, val_mod.resolve_location_name = orig

    lb = out["miner_leaderboard"]
    by_uid = {row["uid"]: row for row in lb}
    assert by_uid[1]["avg_brier"] > 0.0  # Never reset to 0.0000 on idle cron run!
    assert by_uid[4]["avg_brier"] > 0.0
    # Tie-break: higher skill UID 1 must rank strictly ahead of worst-skill UID 4 when both have 0% weight
    idx1 = next(i for i, r in enumerate(lb) if r["uid"] == 1)
    idx4 = next(i for i, r in enumerate(lb) if r["uid"] == 4)
    assert idx1 < idx4


def test_r4_bootstrap_never_duplicates_live_cluster_t0(tmp_path: Path):
    """HIST-* bootstrap must NEVER duplicate a (cluster_id, t0) already settled or pending as LIVE-*."""
    from datetime import datetime, timedelta, timezone
    from firespread.data.firms import FireCluster, FireDetection, SatellitePass
    from firespread.validator import FireSpreadValidator, build_default_miners
    import firespread.validator as val_mod

    state_file = tmp_path / "state.json"
    val = FireSpreadValidator(miners=build_default_miners(), state_path=state_file)
    t0 = datetime(2026, 12, 27, 2, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=11)  # 11h actual gap vs 12h LIVE horizon!
    val.receipt_store.mark_settled(
        "LIVE-AU-DUP-1-202612270200-H12",
        [1, 2, 3, 4],
        {"event_key": "AU-DUP-1|202612270200|H12", "t1_utc": t1.isoformat(), "voided": False},
    )
    assert val.receipt_store.has_cluster_t0_round("AU-DUP-1", t0.isoformat())

    dets0 = [FireDetection(satellite="NOAA-20", lat=-25.0 + 0.004 * i, lon=135.0 + 0.004 * i, dt=t0, frp=45.0, confidence="n", daynight="D") for i in range(5)]
    dets1 = [FireDetection(satellite="NOAA-21", lat=-25.0 + 0.006 * i, lon=135.0 + 0.009 * i, dt=t1, frp=55.0, confidence="n", daynight="N") for i in range(6)]
    cl = FireCluster(
        cluster_id="AU-DUP-1", region="Northern Territory", center_lat=-25.0, center_lon=135.0,
        passes=[SatellitePass(dt=t0, detections=dets0), SatellitePass(dt=t1, detections=dets1)],
        total_detections=11, max_frp=55.0, spread_km=2.0, latest_dt=t1,
    )
    wx_h = {"temp": 34.0, "rh": 22.0, "wspd": 18.0, "wdir": 90.0, "cloud": 5.0, "precip": 0.0}
    wx_series = {t0 + timedelta(hours=h): wx_h for h in range(-2, 26)}

    orig = (val_mod.fetch_firms_detections, val_mod.extract_fire_clusters, val_mod.fetch_weather_batch, val_mod.fetch_elevation_grid, val_mod.fetch_fuel_grid, val_mod.resolve_location_name)
    val_mod.fetch_firms_detections = lambda *a, **kw: dets0 + dets1
    val_mod.extract_fire_clusters = lambda *a, **kw: [cl]
    val_mod.fetch_weather_batch = lambda coords, *a, **kw: {(round(lat, 3), round(lon, 3)): wx_series for lat, lon in coords}
    val_mod.fetch_elevation_grid = lambda *a, **kw: [[10.0] * 21 for _ in range(21)]
    val_mod.fetch_fuel_grid = lambda *a, **kw: None
    val_mod.resolve_location_name = lambda *a, **kw: "Alice Springs, NT"
    try:
        out = val.run_live_cycle(max_clusters=1, submit_on_chain=False, allow_historical_bootstrap=True)
    finally:
        val_mod.fetch_firms_detections, val_mod.extract_fire_clusters, val_mod.fetch_weather_batch, val_mod.fetch_elevation_grid, val_mod.fetch_fuel_grid, val_mod.resolve_location_name = orig

    assert not any(r["round_id"].startswith("HIST-AU-DUP-1-") for r in out["verified_rounds"])


def test_r4_ml_rehydrates_balanced_history_across_restarts_without_hist_flood(tmp_path: Path):
    """Once live rounds are active (>=4), validator suppresses HIST-* flood while still rehydrating 7d day+night ML history."""
    from datetime import datetime, timedelta, timezone
    from firespread.data.firms import FireCluster, FireDetection, SatellitePass
    from firespread.miners import CalibratedSpatioMLMiner
    from firespread.validator import FireSpreadValidator, build_default_miners
    import firespread.validator as val_mod

    state_file = tmp_path / "state.json"
    val = FireSpreadValidator(miners=build_default_miners(), state_path=state_file)
    val.miner_round_counts = {1: 6, 2: 6, 3: 6, 4: 6}
    # Build 6 chronological day+night passes (5 completed transitions, latest pass is live t0)
    base_dt = datetime(2026, 12, 24, 4, 0, tzinfo=timezone.utc)
    passes: list[SatellitePass] = []
    all_dets: list[FireDetection] = []
    for k in range(6):
        dt = base_dt + timedelta(hours=11 * k)
        # Alternate expansion (day) and shrinkage (night) so y_all has both 0 and 1 classes and grids change
        count = 4 + (4 if k % 2 == 1 else 0)
        shift = 0.008 * k
        dets = [
            FireDetection(
                satellite="NOAA-20" if k % 2 == 0 else "NOAA-21",
                lat=-25.0 + 0.005 * i + shift * 0.4,
                lon=135.0 + 0.005 * i + shift,
                dt=dt,
                frp=45.0 + 5.0 * k,
                confidence="n",
                daynight="D" if k % 2 == 0 else "N",
            )
            for i in range(count)
        ]
        passes.append(SatellitePass(dt=dt, detections=dets))
        all_dets.extend(dets)
        val.receipt_store.mark_settled(
            f"HIST-AU-ML-1-{dt.strftime('%Y%m%d%H%M')}",
            [1, 2, 3, 4],
            {"t1_utc": (dt + timedelta(hours=11)).isoformat(), "voided": False, "mode": "historical_bootstrap"},
        )
    val._sync_state_to_store()

    # Reload into a brand-new validator instance (simulating stateless GitHub Actions cron run)
    val2 = FireSpreadValidator(miners=build_default_miners(), state_path=state_file)
    cl = FireCluster(
        cluster_id="AU-ML-1", region="Northern Territory", center_lat=-25.0, center_lon=135.0,
        passes=passes, total_detections=len(all_dets), max_frp=80.0, spread_km=4.0, latest_dt=passes[-1].dt,
    )
    wx_h = {"temp": 34.0, "rh": 22.0, "wspd": 18.0, "wdir": 90.0, "cloud": 5.0, "precip": 0.0}
    wx_series = {base_dt + timedelta(hours=h): wx_h for h in range(-2, 90)}

    orig = (val_mod.fetch_firms_detections, val_mod.extract_fire_clusters, val_mod.fetch_weather_batch, val_mod.fetch_elevation_grid, val_mod.fetch_fuel_grid, val_mod.resolve_location_name)
    val_mod.fetch_firms_detections = lambda *a, **kw: all_dets
    val_mod.extract_fire_clusters = lambda *a, **kw: [cl]
    val_mod.fetch_weather_batch = lambda coords, *a, **kw: {(round(lat, 3), round(lon, 3)): wx_series for lat, lon in coords}
    val_mod.fetch_elevation_grid = lambda *a, **kw: [[10.0] * 21 for _ in range(21)]
    val_mod.fetch_fuel_grid = lambda *a, **kw: None
    val_mod.resolve_location_name = lambda *a, **kw: "Alice Springs, NT"
    try:
        out = val2.run_live_cycle(max_clusters=1, submit_on_chain=False, allow_historical_bootstrap=True)
    finally:
        val_mod.fetch_firms_detections, val_mod.extract_fire_clusters, val_mod.fetch_weather_batch, val_mod.fetch_elevation_grid, val_mod.fetch_fuel_grid, val_mod.resolve_location_name = orig

    # Zero HIST-* diagnostic rounds emitted once live verification is established
    assert not any(r.get("settlement_mode") == "historical_bootstrap" for r in out["verified_rounds"])
    # EmberML was rehydrated and fitted on >=4 completed zero-lookahead pairs across stateless restart!
    ml_miner = next(m for m in val2.miners if isinstance(m, CalibratedSpatioMLMiner))
    assert ml_miner._model is not None
    assert ml_miner._fitted_rounds >= 4


def test_r4_pending_cluster_outside_top_k_gets_weather_and_settles_non_void(tmp_path: Path):
    """A pending LIVE-* cluster that drops outside top_clusters[:max_clusters] before T1 must still get T1 weather."""
    from datetime import datetime, timedelta, timezone
    from firespread.data.firms import FireCluster, FireDetection, SatellitePass
    from firespread.data.grid import detections_to_grids
    from firespread.protocol import FireChallenge, WeatherContext, format_utc_z, generate_round_id
    from firespread.validator import FireSpreadValidator, build_default_miners
    import firespread.validator as val_mod

    now_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    t0 = now_dt - timedelta(hours=13)
    t1 = t0 + timedelta(hours=11)

    # Pending cluster AU-PEND-2 is ranked #2 (outside max_clusters=1!)
    dets_p0 = [FireDetection(satellite="NOAA-20", lat=-28.0 + 0.004 * i, lon=130.0 + 0.004 * i, dt=t0, frp=40.0, confidence="n", daynight="D") for i in range(4)]
    dets_p1 = [FireDetection(satellite="NOAA-21", lat=-28.0 + 0.006 * i, lon=130.0 + 0.009 * i, dt=t1, frp=60.0, confidence="n", daynight="N") for i in range(6)]
    cl_pending = FireCluster(
        cluster_id="AU-PEND-2", region="South Australia", center_lat=-28.0, center_lon=130.0,
        passes=[SatellitePass(dt=t0, detections=dets_p0), SatellitePass(dt=t1, detections=dets_p1)],
        total_detections=10, max_frp=60.0, spread_km=2.5, latest_dt=t1,
    )
    # Bigger cluster ranked #1 (occupies top_clusters[:1])
    dets_top = [FireDetection(satellite="NOAA-20", lat=-20.0 + 0.004 * i, lon=120.0 + 0.004 * i, dt=t1, frp=120.0, confidence="n", daynight="D") for i in range(8)]
    cl_top = FireCluster(
        cluster_id="AU-TOP-1", region="Western Australia", center_lat=-20.0, center_lon=120.0,
        passes=[SatellitePass(dt=t1, detections=dets_top)],
        total_detections=8, max_frp=120.0, spread_km=1.5, latest_dt=t1,
    )

    state_file = tmp_path / "state.json"
    miners = build_default_miners()
    val = FireSpreadValidator(miners=miners, state_path=state_file)
    g0, frp0 = detections_to_grids(dets_p0, -28.0, 130.0)
    ch_pend = FireChallenge(
        round_id=generate_round_id("AU-PEND-2", t0, prefix="LIVE-", horizon_hours=12.0),
        cluster_id="AU-PEND-2", region="South Australia", center_lat=-28.0, center_lon=130.0,
        t0_utc=format_utc_z(t0), horizon_hours=12.0, grid_size=21, cell_size_km=1.0,
        fire_grid_t0=g0, frp_grid_t0=frp0, elevation_grid=[[15.0] * 21 for _ in range(21)],
        weather=WeatherContext(temp_c=35.0, rh_pct=20.0, wind_speed_kmh=22.0, wind_to_deg=120.0, ux=19.0, uy=-11.0, cloud_cover_pct=5.0),
        active_pixel_count=4, max_frp=40.0, location_name="Eucla, SA",
    )
    val.receipt_store.register_challenge(ch_pend)
    pre_ts = format_utc_z(t0 + timedelta(minutes=15))
    for m in miners:
        fc = m.forecast(ch_pend)
        fc.source = "local"
        fc.challenge_hash = ch_pend.compute_challenge_hash()
        fc.submitted_at_utc = pre_ts
        fc.received_at_utc = pre_ts
        ok, reason, _ = val.receipt_store.record_receipt(ch_pend, fc, received_at_utc=t0 + timedelta(minutes=15))
        assert ok, reason

    wx_h = {"temp": 34.0, "rh": 22.0, "wspd": 18.0, "wdir": 90.0, "cloud": 8.0, "precip": 0.0}
    wx_series = {t0 + timedelta(hours=h): wx_h for h in range(-2, 28)}
    requested_coords: list[tuple[float, float]] = []

    def _fake_wx(coords, *a, **kw):
        requested_coords.extend(coords)
        return {(round(lat, 3), round(lon, 3)): wx_series for lat, lon in coords}

    orig = (val_mod.fetch_firms_detections, val_mod.extract_fire_clusters, val_mod.fetch_weather_batch, val_mod.fetch_elevation_grid, val_mod.fetch_fuel_grid, val_mod.resolve_location_name)
    val_mod.fetch_firms_detections = lambda *a, **kw: dets_p0 + dets_p1 + dets_top
    val_mod.extract_fire_clusters = lambda *a, **kw: [cl_top, cl_pending]
    val_mod.fetch_weather_batch = _fake_wx
    val_mod.fetch_elevation_grid = lambda *a, **kw: [[15.0] * 21 for _ in range(21)]
    val_mod.fetch_fuel_grid = lambda *a, **kw: None
    val_mod.resolve_location_name = lambda *a, **kw: "Eucla, SA"
    try:
        out = val.run_live_cycle(max_clusters=1, submit_on_chain=False, allow_historical_bootstrap=False)
    finally:
        val_mod.fetch_firms_detections, val_mod.extract_fire_clusters, val_mod.fetch_weather_batch, val_mod.fetch_elevation_grid, val_mod.fetch_fuel_grid, val_mod.resolve_location_name = orig

    assert any(abs(lat - (-28.0)) < 0.01 and abs(lon - 130.0) < 0.01 for lat, lon in requested_coords)
    settled = [r for r in out["verified_rounds"] if r["cluster_id"] == "AU-PEND-2"]
    assert len(settled) == 1
    assert settled[0]["voided"] is False
    assert settled[0]["cloud_data_status"] == "observed"


def test_batch1_connected_components_keeps_cross_seam_fire_intact_and_t1_complete(tmp_path: Path):
    """Distance-based clustering must keep a fire straddling a 0.16° seam unified and preserve cross-seam T1 pixels."""
    from datetime import datetime, timedelta, timezone
    from firespread.data.firms import FireDetection, extract_fire_clusters, filter_detections_in_window
    from firespread.data.grid import detections_to_grids

    # 0.16° seam lies at lat = -24.08 (since -24.08 / 0.16 = -150.5)
    t0 = datetime(2026, 12, 27, 4, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=11)
    dets: list[FireDetection] = []
    # 7 pixels just north of seam (-24.065) and 7 pixels just south of seam (-24.095) (~3.3 km apart < 5.5 km link_km)
    for i in range(7):
        dets.append(FireDetection("NOAA-20", -24.065 + 0.002 * i, 132.0 + 0.003 * i, t0, 45.0, "nominal", "D"))
        dets.append(FireDetection("NOAA-21", -24.095 - 0.002 * i, 132.0 + 0.003 * i, t1, 60.0, "nominal", "N"))
    clusters = extract_fire_clusters(dets, min_detections=10, min_passes=2, min_spread_km=1.0)
    # Old fixed 0.16° bucketing split this into 2 clusters (each with only 1 pass -> 0 clusters!); connected components keeps 1!
    assert len(clusters) == 1
    assert clusters[0].total_detections == 14
    assert len(clusters[0].passes) == 2

    # Full-stream spatial T1 window must include a spot fire 4 km away even if it belongs to another source
    spot = FireDetection("MODIS-Aqua", -24.035, 132.01, t1 + timedelta(minutes=30), 80.0, "85", "N")
    t1_win = filter_detections_in_window(dets + [spot], -24.065, 132.0, t1)
    g1, _ = detections_to_grids(t1_win, -24.065, 132.0)
    assert sum(1 for row in g1 for v in row if v > 0.0) >= 2


def test_batch1_rothermel_responds_to_horizon_rain_and_frp():
    """Upgraded RothermelWind-CA must physically scale with horizon_hours, rainfall damping, and FRP intensity."""
    from dataclasses import replace as dc_replace
    from firespread.protocol import WeatherContext

    rounds = _snapshot_rounds()
    base_ch = _round_challenge(rounds[0])
    miner = WindSlopePhysicsMiner(2, "hk_phys")

    dry_wx = WeatherContext(
        temp_c=36.0, rh_pct=18.0, wind_speed_kmh=24.0, wind_to_deg=110.0,
        ux=22.5, uy=-8.2, cloud_cover_pct=5.0, precip_mm=0.0, antecedent_rain_72h_mm=0.0,
    )
    wet_wx = dc_replace(dry_wx, precip_mm=10.0, antecedent_rain_72h_mm=25.0)
    g0 = base_ch.fire_grid_t0
    low_frp = [[4.0 if v > 0 else 0.0 for v in row] for row in g0]
    high_frp = [[250.0 if v > 0 else 0.0 for v in row] for row in g0]

    p_6h = np.asarray(miner.predict_grid(dc_replace(base_ch, weather=dry_wx, horizon_hours=6.0)))
    p_15h = np.asarray(miner.predict_grid(dc_replace(base_ch, weather=dry_wx, horizon_hours=15.0)))
    p_dry = np.asarray(miner.predict_grid(dc_replace(base_ch, weather=dry_wx, horizon_hours=12.0)))
    p_wet = np.asarray(miner.predict_grid(dc_replace(base_ch, weather=wet_wx, horizon_hours=12.0)))
    p_low_frp = np.asarray(miner.predict_grid(dc_replace(base_ch, weather=dry_wx, frp_grid_t0=low_frp)))
    p_high_frp = np.asarray(miner.predict_grid(dc_replace(base_ch, weather=dry_wx, frp_grid_t0=high_frp)))

    assert float(p_15h.sum()) > float(p_6h.sum())
    assert float(p_wet.sum()) < float(p_dry.sum()) * 0.85
    assert float(p_high_frp.sum()) > float(p_low_frp.sum())


def test_batch2_fuel_grid_and_vpd_protocol_hash_and_wire_validation(tmp_path: Path):
    """Optional Sentinel-2 fuel_grid and Open-Meteo vpd_kpa/soil_moisture preserve backward-compatible hashes,
    survive receipt-store & HTTP wire serialization identically, validate bounds strictly, and decode PNG8."""
    import struct
    import zlib
    import pytest
    from pydantic import ValidationError
    from firespread.data.weather import _decode_u8_png_grayscale
    from firespread.miner_server import ChallengePayload
    from firespread.receipt_store import ValidatorReceiptStore

    ch_legacy, g0, elev = _synthetic_challenge()
    d_legacy = ch_legacy.to_dict()
    assert "fuel_grid" not in d_legacy
    assert "vpd_kpa" not in d_legacy["weather"]
    assert "soil_moisture" not in d_legacy["weather"]

    fuel = [[0.0 if x == 0 else (0.15 if x == 1 else 0.95) for x in range(21)] for _ in range(21)]
    wx_rich = WeatherContext(
        temp_c=37.0, rh_pct=18.0, wind_speed_kmh=28.0, wind_to_deg=65.0,
        ux=25.4, uy=11.8, cloud_cover_pct=10.0, precip_mm=0.0, antecedent_rain_72h_mm=2.0,
        vpd_kpa=4.25, soil_moisture=0.12,
    )
    ch_rich = FireChallenge(
        round_id="B2-ROUND-1", cluster_id="AU-B2", region="NSW", center_lat=-33.8, center_lon=150.5,
        t0_utc="2026-12-28T04:00:00Z", horizon_hours=12.0, grid_size=21, cell_size_km=1.0,
        fire_grid_t0=g0, frp_grid_t0=[[85.0 if v > 0 else 0.0 for v in r] for r in g0],
        elevation_grid=elev, weather=wx_rich, active_pixel_count=9, max_frp=85.0, fuel_grid=fuel,
    )
    orig_hash = ch_rich.compute_challenge_hash()

    # 1. ReceiptStore persistence round-trip preserves exact challenge_hash
    store = ValidatorReceiptStore(state_path=tmp_path / "b2_state.json")
    store.register_challenge(ch_rich)
    store2 = ValidatorReceiptStore(state_path=tmp_path / "b2_state.json")
    pending = store2.get_pending_challenge("B2-ROUND-1")
    assert pending is not None
    ch_reloaded, _ = pending
    assert ch_reloaded.fuel_grid is not None
    assert ch_reloaded.weather.vpd_kpa == 4.25
    assert ch_reloaded.weather.soil_moisture == 0.12
    assert ch_reloaded.compute_challenge_hash() == orig_hash

    # 2. FastAPI ChallengePayload wire validation accepts valid fuel_grid & rejects out-of-range fuel_grid
    payload = ChallengePayload.model_validate(ch_rich.to_dict())
    ch_wire = FireChallenge(
        round_id=payload.round_id, cluster_id=payload.cluster_id, region=payload.region,
        location_name=payload.location_name, center_lat=payload.center_lat, center_lon=payload.center_lon,
        t0_utc=payload.t0_utc, horizon_hours=payload.horizon_hours, grid_size=payload.grid_size,
        cell_size_km=payload.cell_size_km, fire_grid_t0=payload.fire_grid_t0,
        frp_grid_t0=payload.frp_grid_t0, elevation_grid=payload.elevation_grid,
        weather=WeatherContext(**payload.weather.model_dump()),
        active_pixel_count=payload.active_pixel_count, max_frp=payload.max_frp,
        nonce=payload.nonce, deadline_utc=payload.deadline_utc, netuid=payload.netuid,
        validator_hotkey=payload.validator_hotkey, fuel_grid=payload.fuel_grid,
    )
    assert ch_wire.compute_challenge_hash() == orig_hash

    bad_dict = ch_rich.to_dict()
    bad_dict["fuel_grid"][0][0] = 1.5  # > 1.0 must fail validation
    with pytest.raises(ValidationError):
        ChallengePayload.model_validate(bad_dict)

    # 3. Zero-dependency pure-Python PNG8 grayscale decoder round-trips synthetic 21x21 class raster
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    expected_rows = [[(1 if x == 0 else (2 if y < 10 else 11)) for x in range(21)] for y in range(21)]
    raw_scanlines = b"".join(bytes([0] + row) for row in expected_rows)
    ihdr = struct.pack(">IIBBBBB", 21, 21, 8, 0, 0, 0, 0)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw_scanlines)) + _chunk(b"IEND", b"")
    assert _decode_u8_png_grayscale(png_bytes, expected_size=21) == expected_rows


def test_batch2_emberml_and_rothermel_respond_to_diurnal_decay_vpd_and_fuel():
    """Both EmberML-WindSlope and RothermelWind-CA respond physically to T1 diurnal cooling/flare,
    VPD/soil dryness, FRP burnout, and Sentinel-2 water/urban/bare fuel firebreaks."""
    from dataclasses import replace as dc_replace

    ch_base, g0, elev = _synthetic_challenge()
    # Center lon = 150E (UTC+10):
    # - T0=16:00Z (02:00 local night) + 12h -> T1=04:00Z (14:00 local PEAK AFTERNOON flare-up!)
    # - T0=04:00Z (14:00 local afternoon) + 12h -> T1=16:00Z (02:00 local OVERNIGHT cooling/fire-decay!)
    wx_dry = WeatherContext(
        temp_c=36.0, rh_pct=18.0, wind_speed_kmh=22.0, wind_to_deg=90.0,
        ux=22.0, uy=0.0, cloud_cover_pct=5.0, precip_mm=0.0, antecedent_rain_72h_mm=0.0,
        vpd_kpa=4.4, soil_moisture=0.08,
    )
    wx_moist = dc_replace(wx_dry, vpd_kpa=0.6, soil_moisture=0.40)

    fuel_forest = [[0.95] * 21 for _ in range(21)]
    fuel_barrier = [[0.95] * 21 for _ in range(21)]
    # Place water (0.0) at immediate downwind cell (x=12, y=10) and urban/bare (0.12) at (x=13, y=10)
    fuel_barrier[10][12] = 0.0
    fuel_barrier[10][13] = 0.12

    ch_day_t1 = dc_replace(ch_base, center_lon=150.0, t0_utc="2026-12-27T16:00:00Z", horizon_hours=12.0, weather=wx_dry, fuel_grid=fuel_forest)
    ch_night_t1 = dc_replace(ch_day_t1, t0_utc="2026-12-28T04:00:00Z")
    ch_moist = dc_replace(ch_day_t1, weather=wx_moist)
    ch_barrier = dc_replace(ch_day_t1, fuel_grid=fuel_barrier)
    ch_low_frp = dc_replace(ch_day_t1, frp_grid_t0=[[5.0 if v > 0 else 0.0 for v in r] for r in g0])
    ch_hi_frp = dc_replace(ch_day_t1, frp_grid_t0=[[220.0 if v > 0 else 0.0 for v in r] for r in g0])

    for miner in (CalibratedSpatioMLMiner(1, "hk_ml"), WindSlopePhysicsMiner(2, "hk_phys")):
        p_day = np.asarray(miner.predict_grid(ch_day_t1))
        p_night = np.asarray(miner.predict_grid(ch_night_t1))
        p_moist = np.asarray(miner.predict_grid(ch_moist))
        p_bar = np.asarray(miner.predict_grid(ch_barrier))
        p_lo = np.asarray(miner.predict_grid(ch_low_frp))
        p_hi = np.asarray(miner.predict_grid(ch_hi_frp))

        assert float(p_day.sum()) > float(p_night.sum()), f"{miner.miner_name} should cool down at nighttime T1"
        assert float(p_day.sum()) > float(p_moist.sum()), f"{miner.miner_name} should damp under low VPD / wet soil"
        assert float(p_hi.sum()) > float(p_lo.sum()), f"{miner.miner_name} should decay on low-FRP embers"
        assert p_bar[10, 12] == 0.0, f"{miner.miner_name} must zero out non-burnable Sentinel-2 water cell"
        assert p_bar[10, 13] < p_day[10, 13] * 0.65, f"{miner.miner_name} must damp urban/bare firebreak cell"


def test_ops_supabase_readback_verification_and_failure_detection(monkeypatch):
    """Post-sync read-back must verify UTC timestamp equality (+00:00 vs Z) and row counts,
    and fail closed on stale timestamps, missing live rows, or HTTP errors."""
    import httpx
    from firespread.storage import FireSpreadStorage

    payload = {
        "generated_at_utc": "2026-12-29T05:30:00Z",
        "live_forecasts": [{"cluster_id": "AU-1"}, {"cluster_id": "AU-2"}],
        "miner_leaderboard": [{"uid": 1}, {"uid": 2}, {"uid": 3}, {"uid": 4}],
    }
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    monkeypatch.delenv("NEXT_PUBLIC_SUPABASE_ANON_KEY", raising=False)

    def _mock_client(routes):
        class _Resp:
            def __init__(self, code: int, body):
                self.status_code = code
                self.is_success = 200 <= code < 300
                self._body = body
                self.text = json.dumps(body)

            def json(self):
                return self._body

        class _Client:
            def __init__(self, *a, **kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def get(self, url, params=None):
                for key, val in routes.items():
                    if url.endswith(key):
                        return _Resp(*val)
                return _Resp(404, [])

        return _Client

    st = FireSpreadStorage(supabase_url="https://example.supabase.co", supabase_key="sb_secret_test")

    # 1. Exact match (+00:00 vs Z) + matching row counts -> verified=True
    monkeypatch.setattr(
        httpx,
        "Client",
        _mock_client(
            {
                "/subnet_status": (200, [{"updated_at": "2026-12-29T05:30:00+00:00"}]),
                "/live_forecasts": (200, [{"cluster_id": "AU-1"}, {"cluster_id": "AU-2"}]),
                "/miner_leaderboard": (200, [{"uid": 1}, {"uid": 2}, {"uid": 3}, {"uid": 4}]),
            }
        ),
    )
    ok = st.verify_supabase_sync(payload, read_key="sb_publishable_anon")
    assert ok["verified"] is True
    assert ok["auth_mode"] == "public_anon"
    assert ok["timestamp_match"] is True
    assert ok["live_forecasts_rows"] == 2

    # 2. Stale updated_at or row mismatch -> verified=False with explicit errors
    monkeypatch.setattr(
        httpx,
        "Client",
        _mock_client(
            {
                "/subnet_status": (200, [{"updated_at": "2026-12-28T00:00:00+00:00"}]),
                "/live_forecasts": (200, [{"cluster_id": "AU-1"}]),
                "/miner_leaderboard": (500, {"message": "db error"}),
            }
        ),
    )
    bad = st.verify_supabase_sync(payload)
    assert bad["verified"] is False
    assert bad["auth_mode"] == "service_key"
    assert bad["timestamp_match"] is False
    assert len(bad["errors"]) == 3


def test_ops_github_step_summary_and_workflow_require_supabase(tmp_path, monkeypatch):
    """GITHUB_STEP_SUMMARY emits a public sync audit table, and workflow enforces --require-supabase
    with realistic off-peak 2-hourly cadence instead of dropped */30."""
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("run_live_cycle_mod", root / "scripts" / "run_live_cycle.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    summary_file = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    payload = {
        "generated_at_utc": "2026-12-29T05:30:00Z",
        "subnet_status": {
            "detections_24h": 420,
            "total_detections_7d": 3200,
            "active_clusters_count": 12,
            "verified_rounds_count": 18,
            "voided_cloud_rounds": 1,
        },
        "live_forecasts": [{"cluster_id": "AU-1"}],
    }
    supa_res = {"synced": True, "tables": {"subnet_status": 200, "live_forecasts": 201}}
    verify_res = {
        "verified": True,
        "auth_mode": "service_key",
        "status_updated_at": "2026-12-29T05:30:00+00:00",
        "live_forecasts_rows": 1,
        "expected_live_forecasts": 1,
        "errors": [],
    }
    mod._write_github_step_summary(payload, supa_res, verify_res)
    text = summary_file.read_text(encoding="utf-8")
    assert "FireSpread Live Sync Audit" in text
    assert "verified=True" in text
    assert "2026-12-29T05:30:00Z" in text

    wf_text = (root / ".github" / "workflows" / "sync-live-fires.yml").read_text(encoding="utf-8")
    assert "*/30" not in wf_text
    assert "--require-supabase" in wf_text
    assert "exit 1" in wf_text


def test_p1_a3_large_smooth_noise_and_hybrid_shrink_iid_coalitions_capped():
    """Residual A3 closure: amp=0.15 smooth-noise (k=4 & k=8, across bases) and hybrid
    shrink+iid / shrink+smooth / smooth+iid / Gaussian / sign coalitions stay <= 1.0."""
    ch, g0, elev = _synthetic_challenge()
    roi = compute_burnable_roi_mask(g0, elev)
    base = compute_climatology_baseline(g0, elev)[roi]
    iso_grid = np.array(ISO.predict_grid(ch), float)
    ml_grid = np.array(ML.predict_grid(ch), float)
    phys_grid = np.array(PHYS.predict_grid(ch), float)
    v = iso_grid[roi]
    mu = float(v.mean())

    # 1. Larger smooth-noise amp=0.15 (was 1.263 on k=4): now <= 1.0 across bases & k=8
    sm15_iso4 = [np.clip(iso_grid + _smooth_noise(50 + i, 0.15), 0, 1)[roi] for i in range(4)]
    sm15_iso8 = [np.clip(iso_grid + _smooth_noise(50 + i, 0.15), 0, 1)[roi] for i in range(8)]
    sm15_ml4 = [np.clip(ml_grid + _smooth_noise(50 + i, 0.15), 0, 1)[roi] for i in range(4)]
    sm15_ph4 = [np.clip(phys_grid + _smooth_noise(50 + i, 0.15), 0, 1)[roi] for i in range(4)]
    assert _total(sm15_iso4, base) <= 1.00
    assert _total(sm15_iso8, base) <= 1.00
    assert _total(sm15_ml4, base) <= 1.00
    assert _total(sm15_ph4, base) <= 1.00
    seed_totals = [
        _total([np.clip(iso_grid + _smooth_noise(s + i, 0.15), 0, 1)[roi] for i in range(4)], base)
        for s in (50, 7, 123, 999, 2026)
    ]
    assert float(np.median(seed_totals)) <= 1.00
    assert max(seed_totals) <= 1.15

    # 2. Hybrid shrink + i.i.d. (was 1.221 / 1.618): now <= 1.0 across ±0.02..±0.04
    for amp in (0.02, 0.03, 0.04):
        vecs = [
            np.clip(mu + a * (v - mu) + np.random.default_rng(50 + i).uniform(-amp, amp, len(v)), 0, 1)
            for i, a in enumerate((1.0, 0.8, 0.6, 0.4))
        ]
        assert _total(vecs, base) <= 1.00

    # 3. Other hybrids & i.i.d. variants: shrink+smooth, smooth+iid, clim+iid, Gaussian, sign
    shr_sm = [
        np.clip(mu + a * (v - mu) + _smooth_noise(50 + i, 0.08)[roi], 0, 1)
        for i, a in enumerate((1.0, 0.85, 0.70, 0.55))
    ]
    sm_iid = [
        np.clip(
            np.clip(iso_grid + _smooth_noise(50 + i, 0.10), 0, 1)[roi]
            + np.random.default_rng(80 + i).uniform(-0.02, 0.02, len(v)),
            0,
            1,
        )
        for i in range(4)
    ]
    clim_iid = [
        np.clip(a * v + (1.0 - a) * base + np.random.default_rng(50 + i).uniform(-0.02, 0.02, len(v)), 0, 1)
        for i, a in enumerate((1.0, 0.8, 0.6, 0.4))
    ]
    gauss4 = [np.clip(v + np.random.default_rng(50 + i).normal(0.0, 0.025, len(v)), 0, 1) for i in range(4)]
    sign4 = [np.clip(v + np.random.default_rng(50 + i).choice([-0.03, 0.03], len(v)), 0, 1) for i in range(4)]
    for coalition in (shr_sm, sm_iid, clim_iid, gauss4, sign4):
        assert _total(coalition, base) <= 1.00


def test_p1_a3_kernel_symmetry_and_zero_random_noise_false_similarity():
    """Similarity kernel is strictly symmetric, assigns 0.0 to RandomNoise vs honest models,
    and preserves all 3 honest reference models >= 0.90 across the 18 snapshot rounds."""
    from firespread.scoring import residual_kernel_similarity

    ch, g0, elev = _synthetic_challenge()
    roi = compute_burnable_roi_mask(g0, elev)
    base = compute_climatology_baseline(g0, elev)[roi]
    iso_v = np.array(ISO.predict_grid(ch), float)[roi]
    ml_v = np.array(ML.predict_grid(ch), float)[roi]
    phys_v = np.array(PHYS.predict_grid(ch), float)[roi]
    mu = float(iso_v.mean())

    # RandomNoise adversary must have 0.0 similarity against every honest model
    rand_v = np.random.default_rng(99).uniform(0.05, 0.95, len(iso_v))
    for hv in (iso_v, ml_v, phys_v):
        assert residual_kernel_similarity(rand_v - base, hv - base, rand_v, hv) == 0.0

    # Strict symmetry k(a, b) == k(b, a) across honest, smooth-noise, and shrink+iid pairs
    sm15_v = np.clip(np.array(ISO.predict_grid(ch), float) + _smooth_noise(50, 0.15), 0, 1)[roi]
    shr_iid_v = np.clip(mu + 0.5 * (iso_v - mu) + np.random.default_rng(51).uniform(-0.03, 0.03, len(iso_v)), 0, 1)
    for a, b in ((iso_v, ml_v), (iso_v, phys_v), (ml_v, phys_v), (iso_v, sm15_v), (iso_v, shr_iid_v)):
        kab = residual_kernel_similarity(a - base, b - base, a, b)
        kba = residual_kernel_similarity(b - base, a - base, b, a)
        assert abs(kab - kba) <= 1e-12

    # All 3 honest models stay >= 0.90 mean anti-copy multiplier across the 18 snapshot rounds
    rounds = _snapshot_rounds()
    for arrivals in ((50, 300, 600), (50, 50, 50)):
        means = [[], [], []]
        for r in rounds:
            ch_r = _round_challenge(r)
            roi_r = compute_burnable_roi_mask(ch_r.fire_grid_t0, ch_r.elevation_grid)
            b_r = compute_climatology_baseline(ch_r.fire_grid_t0, ch_r.elevation_grid)[roi_r]
            vecs_r = [np.array(m.predict_grid(ch_r), float)[roi_r] for m in (ISO, ML, PHYS)]
            mults = compute_anti_copy_multipliers(
                vecs_r, list(arrivals), baseline_vector=b_r, arrival_times_ms=list(arrivals)
            )
            for idx in range(3):
                means[idx].append(mults[idx][0])
        for idx in range(3):
            assert float(np.mean(means[idx])) >= 0.90


def test_p2_reference_miners_ood_stability_and_snapshot_skill_gate():
    """Point 2 (A1 reference-miner quality):
    1. EmberML scale-safe standardization (sd >= 0.35, z clipped to [-3, 3]) prevents OOD logit
       explosion when early training passes share near-constant diurnal/slope/fuel values and
       a test pass shifts to night, steep terrain, or bare fuel.
    2. Both EmberML-WindSlope and RothermelWind-CA clear the +1.0% strict zero-lookahead
       walk-forward proper-skill gate on the committed 18-round real NASA snapshot.
    """
    from dataclasses import replace as dc_replace
    from datetime import datetime, timedelta
    from firespread.scoring import brier_and_logloss, fit_climatology_rates

    # 1. OOD stability under degenerate/constant early training features
    ch_base, g0, elev = _synthetic_challenge()
    flat_elev = [[50.0] * 21 for _ in range(21)]
    uniform_fuel = [[0.85] * 21 for _ in range(21)]
    wx_day = WeatherContext(
        temp_c=35.0, rh_pct=20.0, wind_speed_kmh=18.0, wind_to_deg=90.0,
        ux=18.0, uy=0.0, cloud_cover_pct=5.0, vpd_kpa=3.2, soil_moisture=0.14,
    )
    train_ch, train_gt = [], []
    for k in range(5):
        # All 5 training rounds: flat terrain, identical daytime T1, identical fuel=0.85 -> std ~ 0!
        ch_k = dc_replace(
            ch_base, round_id=f"OOD-TR-{k}", center_lon=150.0,
            t0_utc="2026-12-27T16:00:00Z", horizon_hours=12.0,
            elevation_grid=flat_elev, weather=wx_day, fuel_grid=uniform_fuel,
        )
        g1_k = [row[:] for row in g0]
        g1_k[10][12] = 1.0
        if k % 2 == 0:
            g1_k[10][10] = 0.0
        train_ch.append(ch_k)
        train_gt.append(g1_k)

    ml_ood = CalibratedSpatioMLMiner(1, "hk_ml_ood")
    assert ml_ood.fit_from_history(train_ch, train_gt) is True
    assert ml_ood._res_sd is not None
    assert float(np.min(ml_ood._res_sd)) >= 0.35

    # Regime-shifted test round: overnight T1, steep hill, bare/water fuel, low VPD
    steep_elev = [[50.0 + 25.0 * x for x in range(21)] for _ in range(21)]
    mixed_fuel = [[0.0 if x == 12 else (0.15 if x == 13 else 0.95) for x in range(21)] for _ in range(21)]
    wx_night = WeatherContext(
        temp_c=16.0, rh_pct=78.0, wind_speed_kmh=6.0, wind_to_deg=270.0,
        ux=-6.0, uy=0.0, cloud_cover_pct=30.0, vpd_kpa=0.4, soil_moisture=0.38,
    )
    ch_ood = dc_replace(
        ch_base, round_id="OOD-TE-1", center_lon=150.0,
        t0_utc="2026-12-28T04:00:00Z", horizon_hours=12.0,
        elevation_grid=steep_elev, weather=wx_night, fuel_grid=mixed_fuel,
    )
    p_ood = np.asarray(ml_ood.predict_grid(ch_ood), dtype=float)
    assert np.all(np.isfinite(p_ood))
    assert float(p_ood.min()) >= 0.0 and float(p_ood.max()) <= 0.90
    assert p_ood[10, 12] == 0.0  # Sentinel-2 water barrier still holds after OOD fit
    assert float(p_ood.mean()) < 0.05  # Calm overnight damp fire never blows up

    # 2. Strict zero-lookahead walk-forward skill >= +1.0% for BOTH EmberML & RothermelWind on SNAP-18
    rounds = sorted(_snapshot_rounds(), key=lambda x: x["t0_utc"])
    ml_wf = CalibratedSpatioMLMiner(1, "hk_ml_wf")
    ph_wf = WindSlopePhysicsMiner(2, "hk_ph_wf")
    past_ch, past_gt, past_t0 = [], [], []
    bp_sum = ml_sum = ph_sum = 0.0
    for r in rounds:
        wx_d = r["weather"]
        wx_r = WeatherContext(
            temp_c=float(wx_d["temp_c"]), rh_pct=float(wx_d["rh_pct"]),
            wind_speed_kmh=float(wx_d["wind_speed_kmh"]), wind_to_deg=float(wx_d["wind_to_deg"]),
            ux=float(wx_d["ux"]), uy=float(wx_d["uy"]), cloud_cover_pct=float(wx_d["cloud_cover_pct"]),
            precip_mm=float(wx_d.get("precip_mm", 0.0)),
            antecedent_rain_72h_mm=float(wx_d.get("antecedent_rain_72h_mm", 0.0)),
        )
        g0_r, g1_r = r["fire_grid_t0"], r["ground_truth_grid_t1"]
        ch_r = FireChallenge(
            r["round_id"], r["cluster_id"], r["region"],
            float(r["center_lat"]), float(r["center_lon"]),
            r["t0_utc"], float(r["horizon_hours"]), 21, 1.0,
            g0_r, [[50.0 if v > 0 else 0.0 for v in row] for row in g0_r],
            [[25.0] * 21 for _ in range(21)], wx_r,
        )
        t0_dt = datetime.fromisoformat(ch_r.t0_utc.replace("Z", "+00:00"))
        el_ch, el_gt, el_t0 = [], [], []
        for pch, pgt, pt0 in zip(past_ch, past_gt, past_t0):
            if datetime.fromisoformat(pch.t0_utc.replace("Z", "+00:00")) + timedelta(hours=pch.horizon_hours) <= t0_dt:
                el_ch.append(pch)
                el_gt.append(pgt)
                el_t0.append(pt0)
        if len(el_ch) >= 4:
            ml_wf.fit_from_history(el_ch, el_gt)
        clim = fit_climatology_rates(el_t0, el_gt) if len(el_t0) >= 3 else None
        roi_r = compute_burnable_roi_mask(g0_r, ch_r.elevation_grid)
        y_r = (np.asarray(g1_r, float)[roi_r] > 0.0).astype(float)
        _, _, bp = brier_and_logloss(compute_climatology_baseline(g0_r, ch_r.elevation_grid, clim)[roi_r], y_r)
        _, _, mp = brier_and_logloss(np.asarray(ml_wf.predict_grid(ch_r), float)[roi_r], y_r)
        _, _, pp = brier_and_logloss(np.asarray(ph_wf.predict_grid(ch_r), float)[roi_r], y_r)
        bp_sum += bp
        ml_sum += mp
        ph_sum += pp
        past_ch.append(ch_r)
        past_gt.append(g1_r)
        past_t0.append(g0_r)

    assert (bp_sum - ml_sum) / bp_sum >= 0.015, "EmberML must clearly clear the +1% walk-forward skill gate"
    assert (bp_sum - ph_sum) / bp_sum >= 0.010, "RothermelWind-CA must clearly clear the +1% walk-forward skill gate"


def test_live_settlement_walk_forward_climatology_zero_lookahead_and_v3_cache(tmp_path: Path):
    """Live pre_committed settlement must use strict zero-lookahead walk-forward climatology
    (pt1 <= t0_dt only, never future pairs) and CI workflow must isolate the v3 state epoch."""
    from datetime import datetime, timedelta, timezone
    from firespread.data.firms import FireCluster, FireDetection, SatellitePass
    from firespread.data.grid import detections_to_grids
    from firespread.protocol import format_utc_z, generate_round_id
    from firespread.scoring import compute_climatology_baseline, fit_climatology_rates
    from firespread.validator import FireSpreadValidator, build_default_miners

    t0 = datetime(2026, 12, 28, 6, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=11)

    dets0 = [
        FireDetection("NOAA-20", -26.0 + 0.004 * i, 134.0 + 0.004 * i, t0, 55.0, "n", "D")
        for i in range(5)
    ]
    dets1 = [
        FireDetection("NOAA-21", -26.0 + 0.005 * i, 134.0 + 0.008 * i, t1, 65.0, "n", "N")
        for i in range(6)
    ]
    cl = FireCluster(
        cluster_id="AU-WF-1",
        region="Northern Territory",
        center_lat=-26.0,
        center_lon=134.0,
        passes=[SatellitePass(dt=t0, detections=dets0), SatellitePass(dt=t1, detections=dets1)],
        total_detections=11,
        max_frp=65.0,
        spread_km=2.0,
        latest_dt=t1,
    )
    g0, frp0 = detections_to_grids(dets0, -26.0, 134.0)
    g1, _ = detections_to_grids(dets1, -26.0, 134.0)
    elev = [[20.0] * 21 for _ in range(21)]
    wx_h = {"temp": 35.0, "rh": 20.0, "wspd": 20.0, "wdir": 90.0, "cloud": 5.0, "precip": 0.0}
    wx_map = {(-26.0, 134.0): {t0 + timedelta(hours=h): wx_h for h in range(-2, 26)}}

    def _run_settlement(hist_pairs, tag: str):
        val = FireSpreadValidator(miners=build_default_miners(), state_path=tmp_path / f"st_{tag}.json")
        ch = FireChallenge(
            round_id=generate_round_id("AU-WF-1", t0, prefix="LIVE-", horizon_hours=12.0),
            cluster_id="AU-WF-1",
            region="Northern Territory",
            center_lat=-26.0,
            center_lon=134.0,
            t0_utc=format_utc_z(t0),
            horizon_hours=12.0,
            grid_size=21,
            cell_size_km=1.0,
            fire_grid_t0=g0,
            frp_grid_t0=frp0,
            elevation_grid=elev,
            weather=WeatherContext(35.0, 20.0, 20.0, 90.0, 20.0, 0.0, 5.0),
            active_pixel_count=5,
            max_frp=55.0,
            location_name="Alice Springs, NT",
        )
        val.receipt_store.register_challenge(ch)
        pre_ts = format_utc_z(t0 + timedelta(minutes=10))
        for m in val.miners:
            fc = m.forecast(ch)
            fc.source = "local"
            fc.challenge_hash = ch.compute_challenge_hash()
            fc.submitted_at_utc = pre_ts
            fc.received_at_utc = pre_ts
            ok, reason, _ = val.receipt_store.record_receipt(ch, fc, received_at_utc=t0 + timedelta(minutes=10))
            assert ok, reason
        settled = val.settle_pending_receipts(
            clusters=[cl],
            weather_map=wx_map,
            all_detections=dets0 + dets1,
            historical_pairs=hist_pairs,
        )
        assert len(settled) == 1 and not settled[0].voided
        return settled[0]

    # Build strongly skewed prior pairs (fire burns out completely -> empirical bin rates drop sharply)
    empty_g1 = [[0.0] * 21 for _ in range(21)]
    full_g1 = [[1.0] * 21 for _ in range(21)]
    past_pairs = [
        (t0 - timedelta(hours=36), g0, empty_g1, elev),
        (t0 - timedelta(hours=24), g0, empty_g1, elev),
        (t0 - timedelta(hours=12), g0, empty_g1, elev),
        (t0, g0, empty_g1, elev),  # boundary pt1 == t0 is eligible (zero lookahead)
    ]
    future_pairs = [
        (t0 + timedelta(minutes=1), g0, full_g1, elev),
        (t0 + timedelta(hours=6), g0, full_g1, elev),
        (t0 + timedelta(hours=11), g0, full_g1, elev),
        (t0 + timedelta(hours=24), g0, full_g1, elev),
    ]

    s_none = _run_settlement(None, "none")
    s_future_only = _run_settlement(future_pairs, "future_only")
    s_past_only = _run_settlement(past_pairs, "past_only")
    s_past_and_future = _run_settlement(past_pairs + future_pairs, "past_and_future")

    # 1. Future pairs alone MUST be completely ignored -> exact match with static prior bins
    assert abs(s_future_only.static_baseline_brier - s_none.static_baseline_brier) < 1e-12
    # 2. Eligible past pairs (>=3 with pt1 <= t0) MUST calibrate climatology differently from static bins
    expected_rates = fit_climatology_rates(
        [p[1] for p in past_pairs], [p[2] for p in past_pairs], [p[3] for p in past_pairs]
    )
    assert not np.allclose(
        compute_climatology_baseline(g0, elev, expected_rates),
        compute_climatology_baseline(g0, elev, None),
    )
    assert abs(s_past_only.static_baseline_brier - s_none.static_baseline_brier) > 1e-4
    # 3. Adding future pairs alongside eligible past pairs MUST NOT change a single bit (zero lookahead!)
    assert abs(s_past_and_future.static_baseline_brier - s_past_only.static_baseline_brier) < 1e-12
    for ms_a, ms_b in zip(s_past_and_future.miner_scores, s_past_only.miner_scores):
        assert abs(ms_a.skill_vs_static - ms_b.skill_vs_static) < 1e-12

    # 4. CI workflow uses isolated v3 state cache epoch (no fallback to pre-upgrade v2/v1 state)
    root = Path(__file__).resolve().parent.parent
    wf_text = (root / ".github" / "workflows" / "sync-live-fires.yml").read_text(encoding="utf-8")
    assert "firespread-state-v3-${{ github.run_id }}" in wf_text
    assert "firespread-state-v3-" in wf_text
    assert "firespread-state-v2-" not in wf_text
    assert "firespread-state-v1-" not in wf_text


def test_cross_run_copier_cannot_grief_originator_via_fast_per_run_arrival():
    """High-priority #1: Run-2 copier with faster per-run arrival_ms cannot grief Run-1 originator."""
    from datetime import datetime, timedelta, timezone

    rounds = _snapshot_rounds()
    r = rounds[0]
    ch = _round_challenge(r)
    t0 = datetime(2026, 12, 30, 15, 0, tzinfo=timezone.utc)

    phys = WindSlopePhysicsMiner(1, "hk_orig")
    orig_grid = phys.predict_grid(ch)

    fc_orig = _fc(1, orig_grid, arr=120.0)
    fc_orig.round_id = ch.round_id
    fc_orig.received_at_utc = (t0 + timedelta(minutes=10)).isoformat()

    # Attacker submits an exact copy 2 hours later on a later cron run with faster local arrival_ms=90ms
    fc_copy = _fc(99, [list(row) for row in orig_grid], arr=90.0)
    fc_copy.round_id = ch.round_id
    fc_copy.received_at_utc = (t0 + timedelta(hours=2, minutes=10)).isoformat()

    settlement, _ = settle_round(
        ch, [fc_orig, fc_copy], r["ground_truth_grid_t1"], (t0 + timedelta(hours=12)).isoformat(), {}
    )
    by_uid = {ms.uid: ms for ms in settlement.miner_scores}
    assert by_uid[1].anti_copy_mult == 1.0, f"Originator must keep 1.0x credit, got {by_uid[1].anti_copy_mult}"
    assert by_uid[1].sybil_flag is False
    assert by_uid[1].copycat_flag is False
    assert by_uid[99].copycat_flag is True
    assert by_uid[99].anti_copy_mult < 0.15


def test_commit_window_sealing_and_minimum_t1_lead_time(tmp_path: Path):
    """High-priority #1/#2: seal_challenge blocks cross-run late commits; T1 lead time & 6.5h cap enforced."""
    from datetime import datetime, timedelta, timezone
    from firespread.protocol import format_utc_z, generate_round_id
    from firespread.receipt_store import ValidatorReceiptStore

    t0 = datetime(2026, 12, 30, 15, 0, tzinfo=timezone.utc)
    rounds = _snapshot_rounds()
    ch = _round_challenge(rounds[0])
    ch.round_id = generate_round_id("AU-TEST-1", t0, prefix="LIVE-", horizon_hours=12.0)
    ch.t0_utc = format_utc_z(t0)
    ch.horizon_hours = 12.0
    ch.deadline_utc = format_utc_z(t0 + timedelta(hours=11, minutes=30))

    store = ValidatorReceiptStore(state_path=tmp_path / "state.json")
    store.register_challenge(ch)

    # 1. Late commit > 9.0h after T0 is rejected at ingestion even though explicit deadline was 11.5h
    fc_late = _fc(2, ch.fire_grid_t0)
    fc_late.round_id = ch.round_id
    fc_late.commitment_hash = fc_late.compute_commitment_hash()
    fc_late.challenge_hash = ch.compute_challenge_hash()
    fc_late.submitted_at_utc = format_utc_z(t0 + timedelta(hours=9, minutes=30))
    fc_late.received_at_utc = fc_late.submitted_at_utc
    ok_late, reason_late, _ = store.record_receipt(ch, fc_late, received_at_utc=t0 + timedelta(hours=9, minutes=30))
    assert ok_late is False and "late_after_deadline" in reason_late

    # 2. Receipt accepted at T0 + 7.0h passes ingestion (<= 9.0h), then rejected at settlement if T1 is only 1h later
    fc_edge = _fc(3, ch.fire_grid_t0)
    fc_edge.round_id = ch.round_id
    fc_edge.commitment_hash = fc_edge.compute_commitment_hash()
    fc_edge.challenge_hash = ch.compute_challenge_hash()
    fc_edge.submitted_at_utc = format_utc_z(t0 + timedelta(hours=7))
    fc_edge.received_at_utc = fc_edge.submitted_at_utc
    ok_edge, reason_edge, rec_edge = store.record_receipt(ch, fc_edge, received_at_utc=t0 + timedelta(hours=7))
    assert ok_edge is True and rec_edge is not None, reason_edge
    # Settlement with T1 at T0 + 8.0h -> only 1h lead time (< 2h MIN_COMMIT_LEAD_TIME_S) -> dropped!
    assert store.receipts_to_forecasts([rec_edge], t1_utc=t0 + timedelta(hours=8), challenge=ch) == []
    # Settlement with T1 at T0 + 11.0h -> 4h lead time (>= 2h) -> accepted!
    assert len(store.receipts_to_forecasts([rec_edge], t1_utc=t0 + timedelta(hours=11), challenge=ch)) == 1

    # 3. Sealing the round permanently blocks any further commits from other UIDs on later cron runs
    assert store.seal_challenge(ch.round_id, sealed_at_utc=t0 + timedelta(hours=4, minutes=31)) is True
    assert store.is_commit_window_closed(ch.round_id, now_utc=t0 + timedelta(hours=4, minutes=32)) is True
    fc_cross_run = _fc(9, ch.fire_grid_t0)
    fc_cross_run.round_id = ch.round_id
    fc_cross_run.commitment_hash = fc_cross_run.compute_commitment_hash()
    fc_cross_run.challenge_hash = ch.compute_challenge_hash()
    fc_cross_run.submitted_at_utc = format_utc_z(t0 + timedelta(hours=4, minutes=35))
    fc_cross_run.received_at_utc = fc_cross_run.submitted_at_utc
    ok_sealed, reason_sealed, _ = store.record_receipt(ch, fc_cross_run, received_at_utc=t0 + timedelta(hours=4, minutes=35))
    assert ok_sealed is False and reason_sealed == "commit_window_closed"


def test_anti_cherry_picking_and_rolling_pooled_recovery():
    """High-priority #3/#4: selective skipping hurts cherry-pickers; upgraded miners recover under rolling decay."""
    rounds = _snapshot_rounds()
    phys = WindSlopePhysicsMiner(1, "hk_honest")
    iso = IsotropicDiffusionMiner(2, "hk_cherry")

    # Classify rounds by whether iso beats baseline (cherry-picker only answers easy rounds)
    ema_all, pooled_all, counts_all = {}, {}, {}
    ema_cp, pooled_cp, counts_cp = {}, {}, {}
    for rep in range(2):
        for idx, r in enumerate(rounds):
            ch = _round_challenge(r)
            gt = r["ground_truth_grid_t1"]
            f_h = _fc(1, phys.predict_grid(ch))
            f_h.round_id = f"{ch.round_id}-r{rep}"
            f_c = _fc(2, iso.predict_grid(ch))
            f_c.round_id = f"{ch.round_id}-r{rep}"

            # Honest miner answers every round
            _, ema_all = settle_round(
                ch, [f_h], gt, "2026-12-24T18:00:00+00:00",
                ema_all, pooled_stats=pooled_all, miner_round_counts=counts_all, expected_uids=[1],
            )
            # Cherry-picker skips every other round (50% absent) after its first round
            present = [f_c] if (idx == 0 and rep == 0) or (idx % 2 == 0) else []
            _, ema_cp = settle_round(
                ch, present, gt, "2026-12-24T18:00:00+00:00",
                ema_cp, pooled_stats=pooled_cp, miner_round_counts=counts_cp, expected_uids=[2],
            )

    # Absent penalty must drive 50%-skipping cherry-picker below gate (zero/near-zero EMA)
    cp_pooled_skill = pooled_cp[2]["proper_gain_sum"] / max(pooled_cp[2]["base_proper_sum"], 0.05)
    assert cp_pooled_skill < 0.01, f"50% cherry-picker should fail +1% gate, got pooled skill={cp_pooled_skill:.4f}"
    assert ema_cp.get(2, 0.0) < 1e-3, f"50% cherry-picker must not bank EMA, got {ema_cp.get(2, 0.0)}"

    # Rolling EMA_POOLED_DECAY=0.98 lets an upgraded model recover from early bad rounds
    ema_rec, pooled_rec, counts_rec = {}, {}, {}
    bad_grid = [[0.45] * 21 for _ in range(21)]
    for i in range(4):
        ch = _round_challenge(rounds[i])
        f_bad = _fc(7, bad_grid)
        f_bad.round_id = f"bad-{i}"
        _, ema_rec = settle_round(
            ch, [f_bad], rounds[i]["ground_truth_grid_t1"], "2026-12-24T18:00:00+00:00",
            ema_rec, pooled_stats=pooled_rec, miner_round_counts=counts_rec, expected_uids=[7],
        )
    assert ema_rec.get(7, 0.0) == 0.0
    # Now miner upgrades to a strong calibrated model (ground-truth-blended good predictor) over 40 rounds
    for k in range(45):
        r = rounds[k % len(rounds)]
        ch = _round_challenge(r)
        gt_arr = np.asarray(r["ground_truth_grid_t1"], dtype=float)
        base_arr = compute_climatology_baseline(ch.fire_grid_t0, ch.elevation_grid)
        good_grid = np.clip(0.85 * base_arr + 0.15 * gt_arr, 0.001, 0.90).tolist()
        f_good = _fc(7, good_grid)
        f_good.round_id = f"good-{k}"
        _, ema_rec = settle_round(
            ch, [f_good], r["ground_truth_grid_t1"], "2026-12-24T18:00:00+00:00",
            ema_rec, pooled_stats=pooled_rec, miner_round_counts=counts_rec, expected_uids=[7],
        )
    assert ema_rec.get(7, 0.0) > 0.01, f"Upgraded miner should recover under rolling pooled decay, got ema={ema_rec.get(7, 0.0)}"


def test_private_validator_state_backup_restore_and_rls_schema(tmp_path: Path, monkeypatch):
    """Medium-priority #5: private Supabase state backup/restore survives 7d cache eviction without public exposure."""
    import json as _json
    import firespread.storage as st_mod
    from firespread.storage import FireSpreadStorage

    remote_db: dict[str, dict] = {}
    table_missing = False

    class _Resp:
        def __init__(self, code: int, body):
            self.status_code = code
            self._body = body
            self.is_success = 200 <= code < 300
            self.text = body if isinstance(body, str) else _json.dumps(body)

        def json(self):
            return self._body

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, json=None):
            if table_missing:
                return _Resp(404, '{"code":"PGRST205","message":"Could not find table public.validator_state"}')
            for row in (json or []):
                remote_db[row["epoch"]] = row
            return _Resp(201, [])

        def get(self, url, params=None):
            if table_missing:
                return _Resp(404, '{"code":"PGRST205","message":"Could not find table public.validator_state"}')
            ep = str((params or {}).get("epoch", "")).removeprefix("eq.")
            row = remote_db.get(ep)
            return _Resp(200, [row] if row else [])

    monkeypatch.setattr(st_mod.httpx, "Client", _FakeClient)
    storage = FireSpreadStorage(supabase_url="https://example.supabase.co", supabase_key="service-test-key")

    state_file = tmp_path / "validator_state.json"
    sample_state = {"ema_scores": {"1": 0.041}, "miner_round_counts": {"1": 7}, "pending_rounds": {}}
    state_file.write_text(_json.dumps(sample_state), encoding="utf-8")

    # 1. Backup succeeds & never overwrites existing local file on restore
    b_res = storage.backup_validator_state(state_file, epoch="v3", updated_at_utc="2026-12-31T07:00:00Z")
    assert b_res["backed_up"] is True
    r_skip = storage.restore_validator_state(state_file, epoch="v3")
    assert r_skip["restored"] is False and r_skip["reason"] == "local_state_exists"

    # 2. Simulate 7-day GitHub Actions cache expiration (local file missing) -> restores exact state
    state_file.unlink()
    r_ok = storage.restore_validator_state(state_file, epoch="v3")
    assert r_ok["restored"] is True
    assert _json.loads(state_file.read_text(encoding="utf-8")) == sample_state

    # 3. Graceful degradation if schema.sql migration hasn't been applied yet (404 / PGRST205)
    table_missing = True
    state_file.unlink()
    assert storage.restore_validator_state(state_file, epoch="v3")["reason"] == "table_not_created_run_schema_sql"
    state_file.write_text(_json.dumps(sample_state), encoding="utf-8")
    assert storage.backup_validator_state(state_file, epoch="v3")["reason"] == "table_not_created_run_schema_sql"

    # 4. Schema strictly enforces RLS and zero public read on validator_state
    root = Path(__file__).resolve().parent.parent
    sql = (root / "supabase" / "schema.sql").read_text(encoding="utf-8").lower()
    assert "create table if not exists public.validator_state" in sql
    assert "alter table public.validator_state force row level security" in sql
    assert "revoke all on public.validator_state from anon, authenticated" in sql
    assert 'create policy "public read validator_state"' not in sql


def test_validator_submits_owner_uid_fallback_when_all_miner_weights_are_zero(tmp_path: Path, monkeypatch):
    """All-zero miner scores must replace stale on-chain weights with the owner-UID fallback."""
    import firespread.validator as val_mod
    from firespread.chain import WeightSubmissionResult
    from firespread.validator import FireSpreadValidator, build_default_miners

    submitted_calls: list[tuple[list[int], list[float]]] = []

    class _MockChain:
        network = "test"
        netuid = 781

        def current_block(self):
            return {"block": 9000000}

        def get_metagraph_summary(self):
            return [{"uid": u, "hotkey": f"hk_{u}", "validator_permit": u == 0} for u in (0, 1, 2, 3, 4)]

        def get_owner_fallback_target(self):
            return {
                "uid": 0,
                "hotkey": "hk_0",
                "recycle_or_burn": "Burn",
                "min_allowed_weights": 1,
            }

        def submit_weights(self, uids, weights, **kwargs):
            submitted_calls.append((list(uids), list(weights)))
            return WeightSubmissionResult(
                success=True,
                mode="commit_weights",
                netuid=781,
                block=9000000,
                extrinsic_id="9000000-1",
                message="ok",
                uids=list(uids),
                weights=list(weights),
            )

    monkeypatch.setattr(val_mod, "fetch_firms_detections", lambda window="7d": [])
    monkeypatch.setattr(val_mod, "fetch_weather_batch", lambda coords, **kw: {})

    val = FireSpreadValidator(
        miners=build_default_miners(),
        chain_client=_MockChain(),  # type: ignore[arg-type]
        state_path=tmp_path / "state.json",
    )
    out = val.run_live_cycle(submit_on_chain=True, allow_historical_bootstrap=False)
    assert submitted_calls == [([0], [1.0])]
    assert out["subnet_status"]["last_weights_tx"] == "9000000-1"
    assert out["subnet_status"]["last_weights_fallback"] is True
    assert all(float(row["normalized_weight"]) == 0.0 for row in out["miner_leaderboard"])






