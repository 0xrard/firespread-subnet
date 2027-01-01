"""Rigorous pytest suite for FireSpread Incentive Mechanism & Anti-Gaming defenses."""

from __future__ import annotations

import numpy as np

from firespread.config import GRID_SIZE
from firespread.miners import (
    CalibratedSpatioMLMiner,
    CopycatAdversaryMiner,
    IsotropicDiffusionMiner,
    LazyStaticMiner,
    WindSlopePhysicsMiner,
)
from firespread.protocol import FireChallenge, WeatherContext
from firespread.scoring import (
    brier_and_logloss,
    build_consensus_grid,
    compute_anti_copy_multipliers,
    settle_round,
    timeliness_multiplier,
)


def _make_synthetic_challenge_and_truth(seed: int = 42, cloud: float = 10.0):
    rng = np.random.default_rng(seed)
    n = GRID_SIZE
    g0 = [[0.0] * n for _ in range(n)]
    frp0 = [[0.0] * n for _ in range(n)]
    elev = [[120.0 + 3.0 * x + 2.0 * y for x in range(n)] for y in range(n)]

    # Ignition cluster near center
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            g0[10 + dy][10 + dx] = 1.0
            frp0[10 + dy][10 + dx] = 85.0

    # Wind blowing strongly East-Northeast (ux > 0, uy > 0)
    wx = WeatherContext(
        temp_c=37.0,
        rh_pct=18.0,
        wind_speed_kmh=28.0,
        wind_to_deg=65.0,
        ux=25.4,
        uy=11.8,
        cloud_cover_pct=cloud,
        precip_mm=0.0,
    )
    ch = FireChallenge(
        round_id=f"TEST-{seed}",
        cluster_id="AU-TEST-1",
        region="South Australia",
        center_lat=-30.0,
        center_lon=131.4,
        t0_utc="2026-12-24T06:00:00+00:00",
        horizon_hours=12.0,
        grid_size=n,
        cell_size_km=1.0,
        fire_grid_t0=g0,
        frp_grid_t0=frp0,
        elevation_grid=elev,
        weather=wx,
        active_pixel_count=9,
        max_frp=85.0,
    )

    # Realistic ground truth at T1: core partially burns out, front advances downwind (+x, +y)
    g1 = [[0.0] * n for _ in range(n)]
    for y in range(n):
        for x in range(n):
            if 10 <= x <= 13 and 10 <= y <= 12:
                if rng.random() < 0.45:
                    g1[y][x] = 1.0
    g1[11][12] = 1.0
    g1[11][13] = 1.0
    g1[12][12] = 1.0
    return ch, g1


def test_proper_scoring_bayes_optimality():
    rng = np.random.default_rng(7)
    true_p = np.linspace(0.05, 0.90, 200)
    y = (rng.random(200) < true_p).astype(float)

    _, _, loss_true = brier_and_logloss(true_p, y)
    _, _, loss_overconf = brier_and_logloss(np.where(true_p > 0.4, 0.98, 0.01), y)
    _, _, loss_const = brier_and_logloss(np.full_like(true_p, 0.5), y)

    assert loss_true < loss_overconf
    assert loss_true < loss_const


def test_lazy_static_miner_eliminated_to_zero():
    ch, g1 = _make_synthetic_challenge_and_truth(seed=11)
    m_ml = CalibratedSpatioMLMiner(1, "hk_ml")
    m_phys = WindSlopePhysicsMiner(2, "hk_phys")
    m_iso = IsotropicDiffusionMiner(3, "hk_iso")
    m_lazy = LazyStaticMiner(4, "hk_lazy")

    forecasts = [m.forecast(ch) for m in (m_ml, m_phys, m_iso, m_lazy)]
    settlement, ema = settle_round(ch, forecasts, g1, "2026-12-24T18:00:00+00:00", {})

    by_uid = {s.uid: s for s in settlement.miner_scores}
    assert not settlement.voided
    assert by_uid[4].final_round_score == 0.0
    assert by_uid[4].normalized_weight == 0.0
    assert by_uid[1].normalized_weight > 0.0
    assert by_uid[2].normalized_weight > 0.0
    assert abs(sum(s.normalized_weight for s in settlement.miner_scores) - 1.0) < 1e-6


def test_delayed_copycat_penalized_while_originator_keeps_full_credit():
    ch, g1 = _make_synthetic_challenge_and_truth(seed=22)
    honest = CalibratedSpatioMLMiner(1, "hk_orig")
    copycat = CopycatAdversaryMiner(9, "hk_copy", target_miner=honest, noise_eps=0.0002)

    f_orig = honest.forecast(ch, simulated_extra_latency_ms=0.0)
    f_copy = copycat.forecast(ch, simulated_extra_latency_ms=250.0)  # Arrives 250ms later

    settlement, _ = settle_round(ch, [f_orig, f_copy], g1, "2026-12-24T18:00:00+00:00", {})
    by_uid = {s.uid: s for s in settlement.miner_scores}

    assert by_uid[1].copycat_flag is False
    assert by_uid[1].anti_copy_mult == 1.0
    assert by_uid[1].normalized_weight > 0.75

    # A4: Late identical arrival gets soft cluster penalty (NOT hard-0 for realistic 250ms network RTT)
    assert by_uid[9].copycat_flag is True
    assert 0.0 < by_uid[9].anti_copy_mult < 0.30
    assert by_uid[9].normalized_weight < 0.25


def test_simultaneous_sybil_clones_suffer_quadratic_dilution():
    # Splitting 1 honest model into k=4 simultaneous Sybil hotkeys MUST reduce coalition total reward
    v = np.linspace(0.01, 0.8, 100)
    vecs = [v.copy() for _ in range(4)]
    lats = [50.0, 52.0, 54.0, 55.0]  # All within 15ms simultaneity window
    mults = compute_anti_copy_multipliers(vecs, lats)

    total_coalition_mult = sum(m for m, _, _ in mults)
    for m, is_sybil, is_copy in mults:
        assert is_sybil is True
        assert is_copy is False
        assert abs(m - (1.0 / 16.0)) < 1e-9
    # Coalition of 4 clones gets 4 * (1/16) = 0.25x instead of 4.0x!
    assert abs(total_coalition_mult - 0.25) < 1e-9


def test_cloud_aware_voiding_protects_honest_miners():
    ch, g1 = _make_synthetic_challenge_and_truth(seed=33, cloud=92.0)
    m_ml = CalibratedSpatioMLMiner(1, "hk_ml")
    prior = {1: 0.42}
    settlement, updated = settle_round(ch, [m_ml.forecast(ch)], g1, "2026-12-24T18:00:00+00:00", prior)

    assert settlement.voided is True
    assert "Cloud cover" in (settlement.void_reason or "")
    assert updated == prior


def test_consensus_ignores_zero_weight_adversary():
    ch, _ = _make_synthetic_challenge_and_truth(seed=44)
    f_honest = CalibratedSpatioMLMiner(1, "hk_ml").forecast(ch)
    f_lazy = LazyStaticMiner(4, "hk_lazy").forecast(ch)

    consensus = build_consensus_grid([f_honest, f_lazy], {1: 1.0, 4: 0.0})
    assert consensus == f_honest.prob_grid


def test_timeliness_multiplier_curve():
    assert timeliness_multiplier(200.0) == 1.0
    assert timeliness_multiplier(1500.0) == 1.0
    assert abs(timeliness_multiplier(2750.0) - 0.75) < 1e-6
    assert abs(timeliness_multiplier(4000.0) - 0.5) < 1e-6
    assert timeliness_multiplier(4500.0) == 0.0


def test_coastline_ocean_mask_blocks_water_spread():
    ch, _ = _make_synthetic_challenge_and_truth(seed=55)
    # Top half is land (40 m), bottom half (y < 10) is ocean (0.0 m)
    ch.elevation_grid = [[0.0 if y < 10 else 40.0 for x in range(ch.grid_size)] for y in range(ch.grid_size)]
    for miner in [
        CalibratedSpatioMLMiner(1, "hk_ml"),
        WindSlopePhysicsMiner(2, "hk_phys"),
        IsotropicDiffusionMiner(3, "hk_iso"),
    ]:
        fc = miner.forecast(ch)
        for y in range(10):
            for x in range(ch.grid_size):
                if ch.fire_grid_t0[y][x] == 0.0:
                    assert fc.prob_grid[y][x] == 0.0
        # Land cell adjacent to fire still has positive probability
        assert fc.prob_grid[10][11] > 0.0


def test_missing_elevation_and_frp_grids_do_not_crash_ml_miner():
    from firespread.data.grid import compute_land_mask, extract_cell_features

    ch, g1 = _make_synthetic_challenge_and_truth(seed=66)
    ch.elevation_grid = []
    ch.frp_grid_t0 = []

    X = extract_cell_features(ch)
    assert X.shape == (ch.grid_size * ch.grid_size, 12)
    assert np.all(np.isfinite(X))

    mask_empty = compute_land_mask(ch.elevation_grid, ch.fire_grid_t0)
    assert mask_empty.shape == (ch.grid_size, ch.grid_size)
    assert bool(np.all(mask_empty))

    # Flat all-zero synthetic DEM must also return all-True (and never treat fire_grid_t0 as elev)
    zero_elev = [[0.0] * ch.grid_size for _ in range(ch.grid_size)]
    mask_zero = compute_land_mask(zero_elev, ch.fire_grid_t0)
    assert bool(np.all(mask_zero))

    miner = CalibratedSpatioMLMiner(1, "hk_ml")
    fc = miner.forecast(ch)
    assert len(fc.prob_grid) == ch.grid_size
    assert all(0.0 <= v <= 1.0 for row in fc.prob_grid for v in row)

    # fit_from_history works cleanly with empty or all-zero elevation grids
    challenges, truths = [], []
    for s in range(70, 75):
        c_i, g1_i = _make_synthetic_challenge_and_truth(seed=s)
        c_i.elevation_grid = [] if s % 2 == 0 else [[0.0] * c_i.grid_size for _ in range(c_i.grid_size)]
        challenges.append(c_i)
        truths.append(g1_i)
    assert miner.fit_from_history(challenges, truths) is True
    fc_fitted = miner.forecast(ch)
    assert len(fc_fitted.prob_grid) == ch.grid_size


def test_ml_miner_reset_clears_fitted_state_to_prior():
    ch, _ = _make_synthetic_challenge_and_truth(seed=80)
    fresh = CalibratedSpatioMLMiner(1, "hk_ml")
    prior_grid = fresh.predict_grid(ch)

    miner = CalibratedSpatioMLMiner(1, "hk_ml")
    challenges, truths = [], []
    for s in range(81, 87):
        c_i, g1_i = _make_synthetic_challenge_and_truth(seed=s)
        challenges.append(c_i)
        truths.append(g1_i)
    assert miner.fit_from_history(challenges, truths) is True
    assert miner._fitted_rounds > 0

    miner.reset()
    assert miner._model is None
    assert miner._res_w is None
    assert miner._fitted_rounds == 0
    assert miner.predict_grid(ch) == prior_grid


def test_physics_miner_hot_dry_breeze_preserves_flank_support_and_downwind_order():
    """Bug #1 regression: moderate hot-dry Outback breeze must not hollow upwind/flank cells."""
    n = GRID_SIZE
    g0 = [[0.0] * n for _ in range(n)]
    g0[10][10] = 1.0
    elev = [[45.0] * n for _ in range(n)]
    # Boodarie-like hot-dry moderate breeze (14.3 km/h blowing NW: ux < 0, uy > 0)
    wx = WeatherContext(
        temp_c=37.2,
        rh_pct=29.0,
        wind_speed_kmh=14.3,
        wind_to_deg=306.6,
        ux=-11.48,
        uy=8.53,
        cloud_cover_pct=0.0,
        precip_mm=0.0,
        vpd_kpa=5.09,
        soil_moisture=0.028,
    )
    ch = FireChallenge(
        round_id="TEST-PHYS-BOODARIE",
        cluster_id="AU-TEST-B",
        region="Western Australia",
        center_lat=-20.5,
        center_lon=118.6,
        t0_utc="2026-12-30T19:34:00Z",
        horizon_hours=12.0,
        grid_size=n,
        cell_size_km=1.0,
        fire_grid_t0=g0,
        frp_grid_t0=[[50.0 if v > 0 else 0.0 for v in row] for row in g0],
        elevation_grid=elev,
        weather=wx,
    )
    p = np.asarray(WindSlopePhysicsMiner(2, "hk_phys").predict_grid(ch), dtype=float)

    # 1 km South (upwind-flank) & East (upwind-flank) must stay realistic (never hollowed to ~1-2%)
    assert p[9, 10] >= 0.08
    assert p[10, 11] >= 0.08
    # Downwind (NW: x=9, y=11) must still strictly exceed upwind (SE: x=11, y=9)
    assert p[11, 9] > p[9, 11]


def test_physics_miner_multicell_radiative_saturation_prevents_cool_humid_blowup():
    """Bug #2 regression: Beer-Lambert shielding keeps large cool/humid fires calibrated."""
    n = GRID_SIZE
    g0 = [[0.0] * n for _ in range(n)]
    for y in range(8, 12):
        for x in range(8, 12):
            g0[y][x] = 1.0  # 16 burning cells at T0
    elev = [[100.0] * n for _ in range(n)]
    wx = WeatherContext(
        temp_c=20.0,
        rh_pct=66.0,
        wind_speed_kmh=14.0,
        wind_to_deg=90.0,
        ux=14.0,
        uy=0.0,
        cloud_cover_pct=15.0,
        precip_mm=0.0,
    )
    ch = FireChallenge(
        round_id="TEST-PHYS-MULTICELL",
        cluster_id="AU-TEST-M",
        region="Western Australia",
        center_lat=-33.0,
        center_lon=116.0,
        t0_utc="2026-12-25T16:39:00Z",
        horizon_hours=12.0,
        grid_size=n,
        cell_size_km=1.0,
        fire_grid_t0=g0,
        frp_grid_t0=[[40.0 if v > 0 else 0.0 for v in row] for row in g0],
        elevation_grid=elev,
        weather=wx,
    )
    p = np.asarray(WindSlopePhysicsMiner(2, "hk_phys").predict_grid(ch), dtype=float)
    g0_arr = np.asarray(g0, dtype=float)
    unburned = g0_arr <= 0.0
    # Unburned perimeter around a cool/humid 16-cell fire must stay calibrated (never 40-50%)
    assert float(np.max(p[unburned])) <= 0.30


def test_physics_miner_zero_mean_wind_vector_has_zero_drift_symmetry():
    """Bug #3 regression: ux=uy=0 must produce exact isotropic symmetry even if wind_speed_kmh > 0."""
    n = GRID_SIZE
    g0 = [[0.0] * n for _ in range(n)]
    g0[10][10] = 1.0
    elev = [[100.0] * n for _ in range(n)]
    wx = WeatherContext(
        temp_c=34.0,
        rh_pct=20.0,
        wind_speed_kmh=18.0,
        wind_to_deg=0.0,
        ux=0.0,
        uy=0.0,
        cloud_cover_pct=0.0,
        precip_mm=0.0,
    )
    ch = FireChallenge(
        round_id="TEST-PHYS-CALMVEC",
        cluster_id="AU-TEST-C",
        region="Northern Territory",
        center_lat=-22.0,
        center_lon=132.0,
        t0_utc="2026-12-30T15:00:00Z",
        horizon_hours=12.0,
        grid_size=n,
        cell_size_km=1.0,
        fire_grid_t0=g0,
        frp_grid_t0=[[50.0 if v > 0 else 0.0 for v in row] for row in g0],
        elevation_grid=elev,
        weather=wx,
    )
    p = np.asarray(WindSlopePhysicsMiner(2, "hk_phys").predict_grid(ch), dtype=float)
    assert p[10, 11] == p[10, 9]
    assert p[11, 10] == p[9, 10]
    assert p[10, 11] == p[11, 10]



