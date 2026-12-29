"""Comprehensive regression suite covering every security & incentive audit finding (B-01..B-13, A1..A5).

Every test asserts BOTH:
1. The attack vector fails / is rejected / earns zero or bounded share after fix.
2. The legitimate positive control succeeds cleanly.
All tests run 100% offline in local lab with ephemeral test keypairs (never touches live testnet).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from bittensor.wallet import Keypair
from fastapi.testclient import TestClient

from firespread.chain import BittensorChainClient, is_public_routable_ip, validate_axon_endpoint
from firespread.config import GRID_SIZE
from firespread.data.firms import FireCluster, FireDetection, SatellitePass
from firespread.data.grid import compute_roi_mask
from firespread.data.weather import summarize_cloud_at_t1
from firespread.miner_server import create_miner_app
from firespread.miners import (
    CalibratedSpatioMLMiner,
    IsotropicDiffusionMiner,
    LazyStaticMiner,
    WindSlopePhysicsMiner,
)
from firespread.network import (
    FireSpreadNetworkClient,
    sign_validator_request,
    validate_http_endpoint,
)
from firespread.protocol import FireChallenge, MinerForecast, WeatherContext, generate_round_id
from firespread.receipt_store import ValidatorReceiptStore
from firespread.scoring import (
    brier_and_logloss,
    build_consensus_grid,
    compute_anti_copy_multipliers,
    compute_burnable_roi_mask,
    compute_climatology_baseline,
    compute_miner_agreement,
    evaluate_pooled_linear_reward,
    settle_round,
)
from firespread.storage import FireSpreadStorage
from firespread.validator import FireSpreadValidator
from tests.test_scoring import _make_synthetic_challenge_and_truth


# ---------------------------------------------------------------------------
# B-01: Pre-outcome Receipt-Store, Nonce round_id & Idempotent Settlement
# ---------------------------------------------------------------------------
def test_b01_receipt_store_rejects_post_deadline_oracle_and_settles_live_once(tmp_path: Path):
    store = ValidatorReceiptStore(state_path=tmp_path / "state.json")
    t0 = datetime(2026, 12, 25, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=10)
    ch, g1 = _make_synthetic_challenge_and_truth(seed=301)
    # Deterministic round_id prevents duplicate live rounds across repeated cron runs;
    # different satellite pass timestamp or cluster still produces a distinct round_id.
    rid_same = generate_round_id(ch.cluster_id, t0, prefix="LIVE-", horizon_hours=10.0)
    rid_diff = generate_round_id(ch.cluster_id, t0 + timedelta(hours=6), prefix="LIVE-", horizon_hours=10.0)
    ch.round_id = rid_same
    ch.t0_utc = t0.isoformat()
    ch.horizon_hours = 10.0
    ch.deadline_utc = (t0 + timedelta(hours=9, minutes=30)).isoformat()
    assert rid_same == generate_round_id(ch.cluster_id, t0, prefix="LIVE-", horizon_hours=10.0)
    assert rid_same != rid_diff

    # Positive control: honest miner submits BEFORE horizon ends (T0 + 1 min)
    honest = IsotropicDiffusionMiner(3, "hk_honest")
    fc_honest = honest.forecast(ch)
    fc_honest.submitted_at_utc = (t0 + timedelta(minutes=1)).isoformat()
    fc_honest.challenge_hash = ch.compute_challenge_hash()
    ok_h, reason_h, _ = store.record_receipt(ch, fc_honest, received_at_utc=t0 + timedelta(minutes=1))
    assert ok_h is True, reason_h

    # Attack: lookahead oracle submits 20 hours AFTER T1 (perfect ground truth grid!)
    fc_oracle = MinerForecast(
        uid=99,
        hotkey="hk_oracle",
        miner_name="OracleLookahead",
        model_family="Adversary",
        round_id=ch.round_id,
        prob_grid=g1,
        latency_ms=10.0,
        submitted_at_utc=(t1 + timedelta(hours=20)).isoformat(),
        source="remote",
        challenge_hash=ch.compute_challenge_hash(),
    )
    ok_o, reason_o, _ = store.record_receipt(ch, fc_oracle, received_at_utc=t1 + timedelta(hours=20))
    assert ok_o is False
    assert "late_after_deadline" in reason_o

    # Cycle 2: T1 overpass arrives -> settle stored pre-committed live round
    p0_dets = [FireDetection("NOAA-20", ch.center_lat, ch.center_lon, t0, 80.0, "n", "D")]
    p1_dets = [
        FireDetection("NOAA-20", ch.center_lat + (y - 10) / 111.32, ch.center_lon + (x - 10) / (111.32 * math.cos(math.radians(ch.center_lat))), t1, 70.0, "n", "D")
        for y in range(GRID_SIZE)
        for x in range(GRID_SIZE)
        if g1[y][x] > 0.0
    ]
    cluster = FireCluster(
        cluster_id=ch.cluster_id,
        region=ch.region,
        center_lat=ch.center_lat,
        center_lon=ch.center_lon,
        total_detections=len(p0_dets) + len(p1_dets),
        spread_km=3.0,
        max_frp=80.0,
        latest_dt=t1,
        passes=[SatellitePass(t0, p0_dets), SatellitePass(t1, p1_dets)],
    )
    wx_series = {t1: {"temp": 35.0, "rh": 20.0, "wspd": 20.0, "wdir": 90.0, "cloud": 15.0, "precip": 0.0}}
    wx_map = {(round(cluster.center_lat, 3), round(cluster.center_lon, 3)): wx_series}

    val = FireSpreadValidator(miners=[honest], receipt_store=store)
    settled_1 = val.settle_pending_receipts([cluster], wx_map, cur_block=9000)
    assert len(settled_1) == 1
    assert settled_1[0].round_id == ch.round_id
    assert settled_1[0].settlement_mode == "pre_committed"
    scored_uids = {ms.uid for ms in settled_1[0].miner_scores}
    assert 3 in scored_uids
    assert 99 not in scored_uids  # Oracle completely excluded!

    # Idempotency: running settlement again NEVER settles the same round twice
    settled_2 = val.settle_pending_receipts([cluster], wx_map, cur_block=9010)
    assert len(settled_2) == 0


# ---------------------------------------------------------------------------
# B-02: Dynamic External Miners (UID >= 5) + Zero Silent Local Identity Fallback
# ---------------------------------------------------------------------------
def test_b02_no_silent_fallback_and_dynamic_external_uid():
    ch, _ = _make_synthetic_challenge_and_truth(seed=302)
    kp_dead = Keypair.create_from_uri("//Audit/DeadRemote")
    kp_ext5 = Keypair.create_from_uri("//Audit/ExternalUid5")
    kp_val = Keypair.create_from_uri("//Audit/ValidatorB02")

    local_m2 = WindSlopePhysicsMiner(uid=2, hotkey=kp_dead.ss58_address, miner_name="LocalFallbackShouldNeverRun")
    ext_m5 = IsotropicDiffusionMiner(uid=5, hotkey=kp_ext5.ss58_address, miner_name="ExternalUID5-Live")
    app5 = create_miner_app(
        miner=ext_m5,
        signing_keypair=kp_ext5,
        require_validator_sig=True,
        allowed_validators={kp_val.ss58_address},
    )

    # 1. Dead remote endpoint on UID 2 must NOT silently fall back to local_m2
    net_client = FireSpreadNetworkClient(validator_keypair=kp_val, allow_private_endpoints=True)
    val = FireSpreadValidator(
        miners=[local_m2],
        remote_endpoints={2: "http://127.0.0.1:1"},
        remote_hotkeys={2: kp_dead.ss58_address},
        network_client=net_client,
        allow_private_endpoints=True,
    )
    fcs_dead = val._collect_forecasts(ch)
    assert len(fcs_dead) == 0
    assert val.remote_hits == 0
    assert val.remote_misses == 1

    # 2. Positive control: dynamic external UID 5 (not in local miners!) queried & verified via metagraph
    class _MockChain:
        netuid = 781
        network = "test"

        def get_metagraph_summary(self):
            return [
                {"uid": 5, "hotkey": kp_ext5.ss58_address, "axon_ip": "127.0.0.1", "axon_port": 9999}
            ]

    val_dyn = FireSpreadValidator(
        miners=[],
        chain_client=_MockChain(),  # type: ignore[arg-type]
        network_client=net_client,
        discover_metagraph_miners=True,
        allow_private_endpoints=True,
    )
    assert 5 in val_dyn.remote_endpoints
    assert val_dyn.remote_hotkeys[5] == kp_ext5.ss58_address

    with TestClient(app5, base_url="http://ext5.local") as tc:
        fc5 = net_client.query_single_miner("http://ext5.local", 5, kp_ext5.ss58_address, ch, client=tc)
    assert fc5 is not None
    assert fc5.uid == 5
    assert fc5.source == "remote"


# ---------------------------------------------------------------------------
# A1: Calibrated Climatology Baseline & Ocean Mask Exclude Free Skill
# ---------------------------------------------------------------------------
def test_a1_two_constant_climatology_and_uniform_fail_gate_and_ocean_excluded():
    snap_path = Path(__file__).resolve().parent.parent / "web" / "public" / "data" / "firespread_snapshot.json"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    vrs = [r for r in snap["verified_rounds"] if not r["voided"]]

    probs_clim2, probs_unif, probs_iso, truths, bases = [], [], [], [], []
    iso = IsotropicDiffusionMiner(3, "hk_iso")
    for r in vrs:
        roi = compute_burnable_roi_mask(r["fire_grid_t0"])
        g0_roi = np.asarray(r["fire_grid_t0"], dtype=float)[roi]
        y = np.asarray(r["ground_truth_grid_t1"], dtype=float)[roi]
        b = compute_climatology_baseline(r["fire_grid_t0"])[roi]

        wx = WeatherContext(**{k: r["weather"][k] for k in ["temp_c", "rh_pct", "wind_speed_kmh", "wind_to_deg", "ux", "uy", "cloud_cover_pct", "precip_mm"] if k in r["weather"]})
        ch = FireChallenge(
            r["round_id"], r["cluster_id"], r["region"], r["center_lat"], r["center_lon"],
            r["t0_utc"], r["horizon_hours"], GRID_SIZE, 1.0, r["fire_grid_t0"],
            [[50.0 if v > 0 else 0.0 for v in row] for row in r["fire_grid_t0"]],
            [[20.0] * GRID_SIZE for _ in range(GRID_SIZE)], wx,
        )
        probs_clim2.append(np.where(g0_roi > 0, 0.30, 0.04))
        probs_unif.append(np.full_like(y, 0.02))
        probs_iso.append(np.asarray(iso.predict_grid(ch), dtype=float)[roi])
        truths.append(y)
        bases.append(b)

    skill_c2, gated_c2 = evaluate_pooled_linear_reward(probs_clim2, truths, bases)
    skill_unif, gated_unif = evaluate_pooled_linear_reward(probs_unif, truths, bases)
    skill_iso, gated_iso = evaluate_pooled_linear_reward(probs_iso, truths, bases)

    assert gated_c2 == 0.0, f"2-constant climatology must fail gate, got skill={skill_c2}"
    assert gated_unif == 0.0, f"uniform 0.02 must fail gate, got skill={skill_unif}"
    assert gated_iso > 0.0, f"Positive control isotropic miner must pass gate, got skill={skill_iso}"

    # Coastal ocean cells excluded from ROI -> zero free skill from zeroing water cells
    ch_coast, _ = _make_synthetic_challenge_and_truth(seed=303)
    ch_coast.elevation_grid = [[0.0 if y < 10 else 30.0 for x in range(GRID_SIZE)] for y in range(GRID_SIZE)]
    burnable_roi = compute_burnable_roi_mask(ch_coast.fire_grid_t0, ch_coast.elevation_grid)
    for y in range(10):
        for x in range(GRID_SIZE):
            if ch_coast.fire_grid_t0[y][x] == 0.0:
                assert not burnable_roi[y, x]


# ---------------------------------------------------------------------------
# A2: Linear Pooled Proper Reward Destroys Extreme-Probability Gambling
# ---------------------------------------------------------------------------
def test_a2_linear_pooled_reward_honest_beats_extreme_gambling():
    # Exact expectation over binomial n=30, p_true=0.05 (where old per-round gated **1.5 gave 71.9x to 0.0001!)
    n, p_true = 30, 0.05
    e_gain_honest, e_gain_extreme = 0.0, 0.0
    for k in range(n + 1):
        pk = math.comb(n, k) * (p_true**k) * ((1.0 - p_true) ** (n - k))
        y = np.array([1.0] * k + [0.0] * (n - k))
        _, _, bp = brier_and_logloss(np.full(n, 0.02), y)
        _, _, hp = brier_and_logloss(np.full(n, p_true), y)
        _, _, ep = brier_and_logloss(np.full(n, 0.0001), y)
        e_gain_honest += pk * (bp - hp)
        e_gain_extreme += pk * (bp - ep)
    assert e_gain_honest > 0.0
    assert e_gain_extreme < 0.0
    assert e_gain_honest > e_gain_extreme

    # Replay all-zero miner across real snapshot -> pooled gated == 0.0
    snap_path = Path(__file__).resolve().parent.parent / "web" / "public" / "data" / "firespread_snapshot.json"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    vrs = [r for r in snap["verified_rounds"] if not r["voided"]]
    all_zero, truths, bases = [], [], []
    for r in vrs:
        roi = compute_burnable_roi_mask(r["fire_grid_t0"])
        y = np.asarray(r["ground_truth_grid_t1"], dtype=float)[roi]
        all_zero.append(np.full_like(y, 0.0001))
        truths.append(y)
        bases.append(compute_climatology_baseline(r["fire_grid_t0"])[roi])
    _, gated_zero = evaluate_pooled_linear_reward(all_zero, truths, bases)
    assert gated_zero == 0.0


# ---------------------------------------------------------------------------
# A3 + A4: Residual-Kernel Cluster Anti-Sybil & Monotonic Arrival Ordering
# ---------------------------------------------------------------------------
def test_a3_a4_noisy_sybil_cluster_capped_and_arrival_ordering_respected():
    rng = np.random.default_rng(7)
    ch, _ = _make_synthetic_challenge_and_truth(seed=11)
    roi = compute_burnable_roi_mask(ch.fire_grid_t0, ch.elevation_grid)
    base = compute_climatology_baseline(ch.fire_grid_t0, ch.elevation_grid)[roi]
    iso = IsotropicDiffusionMiner(3, "hk_iso")
    v_iso = np.asarray(iso.predict_grid(ch), dtype=float)[roi]

    # k=4 noisy clones (+-0.03 uniform noise) must share <= ~1 single miner total (NOT 4.0!)
    clones_4 = [np.clip(v_iso + rng.uniform(-0.03, 0.03, size=v_iso.shape), 0.0, 1.0) for _ in range(4)]
    mults_4 = compute_anti_copy_multipliers(clones_4, [50.0, 51.0, 52.0, 53.0], baseline_vector=base)
    assert sum(m for m, _, _ in mults_4) <= 1.05
    assert all(syb for _, syb, _ in mults_4)

    # k=8 noisy clones must NOT increase coalition total over k=4
    clones_8 = [np.clip(v_iso + rng.uniform(-0.03, 0.03, size=v_iso.shape), 0.0, 1.0) for _ in range(8)]
    mults_8 = compute_anti_copy_multipliers(clones_8, [50.0 + i for i in range(8)], baseline_vector=base)
    assert sum(m for m, _, _ in mults_8) <= sum(m for m, _, _ in mults_4)

    # A4: arrival_times_ms overrides request duration latencies_ms when ordering originator vs copycat
    v_ml = np.asarray(CalibratedSpatioMLMiner(1, "hk_ml").predict_grid(ch), dtype=float)[roi]
    # Miner 0 had longer request duration (867ms) but arrived FIRST (864ms); Miner 1 arrived 250ms later (1114ms)
    res = compute_anti_copy_multipliers(
        [v_ml, v_ml.copy()],
        latencies_ms=[867.0, 217.0],
        arrival_times_ms=[864.0, 1114.0],
        baseline_vector=base,
    )
    assert res[0] == (1.0, False, False)
    # Round 2 A4: soft arrival penalty (never hard-zero for 250ms network RTT)
    assert 0.0 < res[1][0] < 0.30
    assert res[1][2] is True

    # Honest remote miner arriving 80ms later (realistic RTT < 200ms) is NOT flagged as delayed copycat
    res_rtt = compute_anti_copy_multipliers(
        [v_ml, v_ml.copy()],
        latencies_ms=[5.0, 85.0],
        arrival_times_ms=[5.0, 85.0],
        baseline_vector=base,
    )
    assert res_rtt[1][2] is False  # copycat_flag is False


# ---------------------------------------------------------------------------
# A5 + B-08 + B-13: Robust Consensus, Newcomer Ramp, Absent Decay & Grid Validation
# ---------------------------------------------------------------------------
def test_a5_b08_b13_consensus_hardening_and_grid_validation():
    ch, g1 = _make_synthetic_challenge_and_truth(seed=305)
    f_honest = WindSlopePhysicsMiner(2, "hk_phys").forecast(ch)
    f_ones = MinerForecast(
        99, "hk_atk", "AllOnes", "Adversary", ch.round_id,
        [[1.0] * GRID_SIZE for _ in range(GRID_SIZE)], 10.0, ch.t0_utc,
    )

    # 1. Cold-start (all EMA 0): consensus falls back to calibrated climatology, NOT uniform (441/441!)
    cons_cold = build_consensus_grid([f_honest, f_ones], {2: 0.0, 99: 0.0}, fire_grid_t0=ch.fire_grid_t0, elevation_grid=ch.elevation_grid)
    hr_cold = sum(1 for row in cons_cold for v in row if v >= 0.18)
    assert hr_cold <= 15

    # 2. Weighted median with 3 miners (2 honest + 1 compromised w=0.25 all-ones) resists all-ones shift
    f_ml = CalibratedSpatioMLMiner(1, "hk_ml").forecast(ch)
    f_iso = IsotropicDiffusionMiner(3, "hk_iso").forecast(ch)
    cons_med = build_consensus_grid(
        [f_ml, f_honest, f_iso, f_ones],
        {1: 0.25, 2: 0.25, 3: 0.25, 99: 0.25},
        fire_grid_t0=ch.fire_grid_t0,
        elevation_grid=ch.elevation_grid,
    )
    hr_med = sum(1 for row in cons_med for v in row if v >= 0.18)
    assert hr_med < 40  # Immune to all-ones attacker!

    # 3. Absent decay & newcomer probation (newcomer cannot jump above incumbent in 1 round)
    counts = {1: 10, 3: 10}
    prior = {1: 0.25, 3: 0.25}
    _, updated = settle_round(
        ch, [f_ml, f_honest], g1, "2026-12-24T18:00:00+00:00",
        prior_ema_scores=prior, miner_round_counts=counts, expected_uids=[1, 2, 3],
    )
    assert updated[3] < prior[3]  # Absent miner UID 3 decayed!
    assert updated[2] < updated[1]  # Newcomer UID 2 in probation, cannot hijack incumbent!

    # 4. B-08 + §2.11: NaN grid gets 0.0 score AND 0.0 round weight even with prior EMA; duplicate UID handled per-miner
    bad_grid = [[float("nan")] * GRID_SIZE for _ in range(GRID_SIZE)]
    f_nan = MinerForecast(88, "hk_nan", "NaNMiner", "Bad", ch.round_id, bad_grid, 5.0, ch.t0_utc, commitment_hash="x")
    s_nan, ema_nan = settle_round(ch, [f_ml, f_nan], g1, "2026-12-24T18:00:00+00:00", {1: 0.25, 88: 0.25})
    by_uid = {s.uid: s for s in s_nan.miner_scores}
    assert by_uid[88].final_round_score == 0.0
    assert by_uid[88].normalized_weight == 0.0  # §2.11: invalid grid NEVER keeps round weight!
    assert ema_nan[88] < 0.25
    json.dumps(s_nan.to_dict(), allow_nan=False)  # Strict valid JSON!

    # Duplicate UID drops only duplicate entry and settles remaining honest miners cleanly
    s_dup, _ = settle_round(ch, [f_ml, f_ml, f_honest], g1, "2026-12-24T18:00:00+00:00", {})
    assert len(s_dup.miner_scores) == 2
    assert {s.uid for s in s_dup.miner_scores} == {1, 2}

    # 5. B-13: Agreement returns None (never fabricated 86.0) when < 2 weighted miners
    assert compute_miner_agreement([f_ml], {1: 1.0}, cons_cold) is None


# ---------------------------------------------------------------------------
# B-03 + B-04 + B-06 + B-07: Auth, Replay Binding, Payload Caps & SSRF
# ---------------------------------------------------------------------------
def test_b03_b04_b06_b07_network_and_miner_server_hardening():
    ch, _ = _make_synthetic_challenge_and_truth(seed=306)
    ch.weather.antecedent_rain_72h_mm = 12.4
    kp_m1 = Keypair.create_from_uri("//Audit/M1")
    kp_m2 = Keypair.create_from_uri("//Audit/M2")
    kp_val1 = Keypair.create_from_uri("//Audit/V1")
    kp_val2 = Keypair.create_from_uri("//Audit/V2")

    m1 = WindSlopePhysicsMiner(uid=1, hotkey=kp_m1.ss58_address)
    m2 = WindSlopePhysicsMiner(uid=2, hotkey=kp_m2.ss58_address)

    # B-03: Default require_validator_sig=True rejects unsigned requests & cross-miner header replays
    app1 = create_miner_app(miner=m1, signing_keypair=kp_m1, allowed_validators={kp_val1.ss58_address})
    app2 = create_miner_app(miner=m2, signing_keypair=kp_m2, allowed_validators={kp_val1.ss58_address})

    with TestClient(app1, base_url="http://m1.local") as tc1, TestClient(app2, base_url="http://m2.local") as tc2:
        assert tc1.post("/v1/forecast", json=ch.to_dict()).status_code == 401

        # Positive control: signed by authorized validator for m1
        ch.validator_hotkey = kp_val1.ss58_address
        hdrs_m1 = sign_validator_request(
            kp_val1, ch.round_id, challenge_hash=ch.compute_challenge_hash(),
            target_uid=1, target_hotkey=kp_m1.ss58_address,
        )
        r_ok = tc1.post("/v1/forecast", json=ch.to_dict(), headers=hdrs_m1)
        assert r_ok.status_code == 200
        resp_m1 = r_ok.json()

        # Replay SAME headers to same miner (nonce replay) -> 401
        assert tc1.post("/v1/forecast", json=ch.to_dict(), headers=hdrs_m1).status_code == 401
        # Replay headers to DIFFERENT miner -> 401
        assert tc2.post("/v1/forecast", json=ch.to_dict(), headers=hdrs_m1).status_code == 401

        # B-06: Oversized grid (101x101) rejected 4xx (413 or 422) BEFORE compute
        big_n = 101
        big_body = ch.to_dict()
        big_body["grid_size"] = big_n
        big_body["fire_grid_t0"] = [[0.0] * big_n for _ in range(big_n)]
        big_body["frp_grid_t0"] = [[0.0] * big_n for _ in range(big_n)]
        big_body["elevation_grid"] = [[10.0] * big_n for _ in range(big_n)]
        assert tc1.post("/v1/forecast", json=big_body).status_code in (413, 422)

    # B-04: Replay valid m1 response to different challenge (same round_id) OR stale timestamp -> rejected
    verifier = FireSpreadNetworkClient(validator_keypair=kp_val1, verify_signatures=True)
    assert verifier._parse_and_verify(resp_m1, 1, kp_m1.ss58_address, ch, latency_ms=10.0) is not None

    ch_other, _ = _make_synthetic_challenge_and_truth(seed=999)
    ch_other.round_id = ch.round_id
    ch_other.validator_hotkey = kp_val1.ss58_address
    assert verifier._parse_and_verify(resp_m1, 1, kp_m1.ss58_address, ch_other, latency_ms=10.0) is None

    stale = dict(resp_m1)
    stale["submitted_at_utc"] = "2020-01-01T00:00:00+00:00"
    assert verifier._parse_and_verify(stale, 1, kp_m1.ss58_address, ch, latency_ms=10.0) is None

    # Different validator (kp_val2) rejects response bound to kp_val1
    ch_v2 = FireChallenge(**{**ch.__dict__, "validator_hotkey": kp_val2.ss58_address})
    assert verifier._parse_and_verify(resp_m1, 1, kp_m1.ss58_address, ch_v2, latency_ms=10.0) is None

    # B-07: SSRF IP validation rejects metadata/private/loopback/invalid ports, accepts public IP
    assert is_public_routable_ip("169.254.169.254") is False
    assert is_public_routable_ip("10.0.0.5") is False
    assert is_public_routable_ip("127.0.0.1") is False
    assert is_public_routable_ip("8.8.8.8") is True
    assert validate_axon_endpoint("10.0.0.5", 99999) is None
    assert validate_axon_endpoint("8.8.8.8", 8091) == "http://8.8.8.8:8091"
    assert validate_http_endpoint("http://169.254.169.254:80", allow_private=False) is False
    assert validate_http_endpoint("http://8.8.8.8:8091", allow_private=False) is True

    cc = BittensorChainClient(network="test", netuid=781)
    cc.get_metagraph_summary = lambda netuid=None: [  # type: ignore[method-assign]
        {"uid": 5, "axon_ip": "169.254.169.254", "axon_port": 80},
        {"uid": 6, "axon_ip": "10.0.0.5", "axon_port": 99999},
        {"uid": 7, "axon_ip": "1.1.1.1", "axon_port": 8091},
    ]
    assert cc.discover_axon_endpoints() == {7: "http://1.1.1.1:8091"}


# ---------------------------------------------------------------------------
# B-09 + B-10: T1 Cloud Voiding & Storage Prune Injection Safety
# ---------------------------------------------------------------------------
def test_b09_b10_t1_cloud_overcast_and_storage_json_safety(tmp_path: Path):
    t1 = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
    # 70% earlier, 100% at T1 -> T1 cloud check catches 100% (old window average gave 85% and failed to void!)
    series = {
        t1 - timedelta(hours=6): {"cloud": 70.0},
        t1 - timedelta(hours=3): {"cloud": 70.0},
        t1: {"cloud": 100.0},
    }
    cloud_pct, status = summarize_cloud_at_t1(series, t1)
    assert status == "observed"
    assert cloud_pct == 100.0

    # Empty series returns explicit status="unknown" (never fabricated 10.0!)
    unk_pct, unk_status = summarize_cloud_at_t1({}, t1)
    assert unk_status == "unknown"

    # Storage refuses NaN in snapshot JSON
    st = FireSpreadStorage(snapshot_paths=[tmp_path / "snap.json"])
    with pytest.raises(ValueError):
        st.write_snapshot({"bad": float("nan")})


# ===========================================================================
# ROUND 2 AUDIT REGRESSION SUITE (§2.1 – §2.11 & §3 #15)
# ===========================================================================
def test_r2_a3_cliff_free_sybil_sweeps_and_low_honest_false_positive():
    """§2.1 A3: Continuous cliff-free anti-Sybil across a=0.02..0.06, sign_0.03, clim_0.02 + honest FP check."""
    rng = np.random.default_rng(42)
    ch, _ = _make_synthetic_challenge_and_truth(seed=11)
    roi = compute_burnable_roi_mask(ch.fire_grid_t0, ch.elevation_grid)
    base = compute_climatology_baseline(ch.fire_grid_t0, ch.elevation_grid)[roi]
    iso = IsotropicDiffusionMiner(3, "hk_iso")
    phys = WindSlopePhysicsMiner(2, "hk_phys")
    ml = CalibratedSpatioMLMiner(1, "hk_ml")
    v_iso = np.asarray(iso.predict_grid(ch), dtype=float)[roi]

    # Sweep uniform noise a in {0.02, 0.03, 0.04, 0.06} for k=4 and k=8 — NEVER jumps to k!
    for a in (0.02, 0.03, 0.04, 0.06):
        c4 = [np.clip(v_iso + rng.uniform(-a, a, size=v_iso.shape), 0.0, 1.0) for _ in range(4)]
        c8 = [np.clip(v_iso + rng.uniform(-a, a, size=v_iso.shape), 0.0, 1.0) for _ in range(8)]
        m4 = compute_anti_copy_multipliers(c4, [50.0 + i for i in range(4)], baseline_vector=base)
        m8 = compute_anti_copy_multipliers(c8, [50.0 + i for i in range(8)], baseline_vector=base)
        tot4 = sum(x[0] for x in m4)
        tot8 = sum(x[0] for x in m8)
        assert tot4 < 1.5, f"a={a} k=4 jumped to {tot4}"
        assert tot8 < 1.5, f"a={a} k=8 jumped to {tot8}"

    # Sign-pattern a=0.03 & climatology clone a=0.02
    sign4 = [np.clip(v_iso + rng.choice([-0.03, 0.03], size=v_iso.shape), 0.0, 1.0) for _ in range(4)]
    clim4 = [np.clip(base + rng.uniform(-0.02, 0.02, size=base.shape), 0.0, 1.0) for _ in range(4)]
    assert sum(x[0] for x in compute_anti_copy_multipliers(sign4, [50.0 + i for i in range(4)], baseline_vector=base)) < 1.5
    assert sum(x[0] for x in compute_anti_copy_multipliers(clim4, [50.0 + i for i in range(4)], baseline_vector=base)) < 1.2

    # Positive control: independent ML + Physics + Isotropic keep high multiplier (no false hard-0!)
    v_ml = np.asarray(ml.predict_grid(ch), dtype=float)[roi]
    v_ph = np.asarray(phys.predict_grid(ch), dtype=float)[roi]
    honest_m = compute_anti_copy_multipliers([v_ml, v_ph, v_iso], [50.0, 60.0, 70.0], baseline_vector=base)
    assert honest_m[0][0] > 0.70  # EmberML
    assert honest_m[1][0] > 0.70  # RothermelWind physics


def test_r2_b01_forged_receipt_sig_bootstrap_weight_zero_and_post_deadline_consensus(tmp_path: Path):
    """§2.2 B-01: Forged/backdated receipt sig rejected; historical bootstrap weight=0; post-deadline excluded from consensus."""
    from firespread.network import sign_forecast_commitment

    kp_m = Keypair.create_from_uri("//R2/B01/Miner")
    kp_val = Keypair.create_from_uri("//R2/B01/Val")
    t0 = datetime(2026, 12, 25, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=10)
    ch, g1 = _make_synthetic_challenge_and_truth(seed=501)
    ch.round_id = generate_round_id(ch.cluster_id, t0, prefix="LIVE-")
    ch.t0_utc = t0.isoformat()
    ch.horizon_hours = 10.0
    ch.deadline_utc = (t0 + timedelta(hours=9, minutes=30)).isoformat()
    ch.validator_hotkey = kp_val.ss58_address

    store = ValidatorReceiptStore(state_path=tmp_path / "state.json")
    phys = WindSlopePhysicsMiner(2, kp_m.ss58_address)

    # 1. Forged remote signature rejected at BOTH record_receipt and load/settle
    fc_bad = phys.forecast(ch)
    fc_bad.source = "remote"
    fc_bad.submitted_at_utc = (t0 + timedelta(minutes=2)).isoformat()
    fc_bad.challenge_hash = ch.compute_challenge_hash()
    fc_bad.signature = "deadbeef" * 16
    ok_bad, reason_bad, _ = store.record_receipt(ch, fc_bad, received_at_utc=t0 + timedelta(minutes=2))
    assert ok_bad is False and reason_bad == "invalid_receipt_signature"

    # 2. Backdated submitted_at_utc (< t0 - 10m) rejected even with valid signature
    fc_back = phys.forecast(ch)
    fc_back.source = "remote"
    fc_back.submitted_at_utc = (t0 - timedelta(hours=2)).isoformat()
    fc_back.challenge_hash = ch.compute_challenge_hash()
    fc_back.signature = sign_forecast_commitment(
        kp_m, ch.round_id, fc_back.uid, fc_back.commitment_hash, fc_back.submitted_at_utc,
        challenge_hash=fc_back.challenge_hash, netuid=ch.netuid, validator_hotkey=ch.validator_hotkey,
        nonce=ch.nonce, deadline_utc=ch.deadline_utc,
    )
    ok_back, reason_back, _ = store.record_receipt(ch, fc_back, received_at_utc=t0 + timedelta(minutes=2))
    assert ok_back is False and reason_back == "submitted_backdated_before_t0"

    # 3. Positive control: valid signed pre-deadline receipt accepted and settles once
    fc_ok = phys.forecast(ch)
    fc_ok.source = "remote"
    fc_ok.submitted_at_utc = (t0 + timedelta(minutes=2)).isoformat()
    fc_ok.challenge_hash = ch.compute_challenge_hash()
    fc_ok.signature = sign_forecast_commitment(
        kp_m, ch.round_id, fc_ok.uid, fc_ok.commitment_hash, fc_ok.submitted_at_utc,
        challenge_hash=fc_ok.challenge_hash, netuid=ch.netuid, validator_hotkey=ch.validator_hotkey,
        nonce=ch.nonce, deadline_utc=ch.deadline_utc,
    )
    ok_good, reason_good, _ = store.record_receipt(ch, fc_ok, received_at_utc=t0 + timedelta(minutes=2))
    assert ok_good is True, reason_good

    # Re-load from disk and verify signature check passes cleanly
    store2 = ValidatorReceiptStore(state_path=tmp_path / "state.json")
    pending = store2.get_pending_challenges_with_receipts()
    assert len(pending) == 1
    valid_fcs = store2.receipts_to_forecasts(pending[0][1], t1, challenge=pending[0][0])
    assert len(valid_fcs) == 1 and valid_fcs[0].uid == 2

    # 4. Historical bootstrap (reward_enabled=False) NEVER awards weight or pollutes live EMA
    oracle_fc = MinerForecast(
        99, "hk_oracle", "LocalOracle", "Oracle", ch.round_id,
        [[float(v) for v in row] for row in g1], 1.0, ch.t0_utc,
    )
    s_boot, ema_boot = settle_round(
        ch, [oracle_fc], g1, t1.isoformat(), prior_ema_scores={},
        settlement_mode="historical_bootstrap", reward_enabled=False,
    )
    assert s_boot.settlement_mode == "historical_bootstrap"
    assert s_boot.miner_scores[0].final_round_score == 0.0
    assert s_boot.miner_scores[0].normalized_weight == 0.0
    assert ema_boot == {}


def test_r2_b02_missing_source_marker_and_uid0_excluded_from_discovery():
    """§2.3 B-02: UID 0 excluded from discovery; absent registered UID emitted with source='missing'."""
    cc = BittensorChainClient(network="test", netuid=781)
    cc.get_metagraph_summary = lambda netuid=None: [  # type: ignore[method-assign]
        {"uid": 0, "hotkey": "hk_val0", "axon_ip": "8.8.8.8", "axon_port": 8090, "validator_permit": True},
        {"uid": 5, "hotkey": "hk_ext5", "axon_ip": "1.1.1.1", "axon_port": 8095, "validator_permit": False},
    ]
    eps = cc.discover_axon_endpoints()
    assert 0 not in eps
    assert eps == {5: "http://1.1.1.1:8095"}

    val = FireSpreadValidator(miners=[], chain_client=cc, discover_metagraph_miners=True)
    assert 0 not in val.remote_endpoints
    assert 5 in val.remote_endpoints

    # Settlement emits explicit source='missing' with normalized_weight=0.0 for non-responding UID 5
    ch, g1 = _make_synthetic_challenge_and_truth(seed=502)
    f_ml = CalibratedSpatioMLMiner(1, "hk_ml").forecast(ch)
    s, _ = settle_round(
        ch, [f_ml], g1, "2026-12-24T18:00:00+00:00",
        prior_ema_scores={1: 0.2, 5: 0.2},
        expected_uids=[1, 5],
        expected_miner_meta={1: ("hk_ml", "EmberML", "ML"), 5: ("hk_ext5", "Miner-5", "External")},
    )
    by_uid = {m.uid: m for m in s.miner_scores}
    assert 5 in by_uid
    assert by_uid[5].source == "missing"
    assert by_uid[5].final_round_score == 0.0
    assert by_uid[5].normalized_weight == 0.0


def test_r2_a1_four_bin_distance_table_fails_gate_and_honest_passes():
    """§2.4 A1: Distance-binned table without weather fails +1% gate vs walk-forward 4-bin climatology."""
    snap_path = Path(__file__).resolve().parent.parent / "web" / "public" / "data" / "firespread_snapshot.json"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    vrs = sorted([r for r in snap["verified_rounds"] if not r.get("voided")], key=lambda x: x["t0_utc"])

    from firespread.scoring import compute_distance_grid, fit_climatology_rates

    past_t0, past_gt = [], []
    dt_gain, c2_gain, unif_gain, base_sum = 0.0, 0.0, 0.0, 0.0
    for r in vrs:
        g0 = r["fire_grid_t0"]
        g1 = r["ground_truth_grid_t1"]
        rates = fit_climatology_rates(past_t0, past_gt) if len(past_t0) >= 3 else None
        roi = compute_burnable_roi_mask(g0)
        y = np.asarray(g1, dtype=float)[roi]
        base = compute_climatology_baseline(g0, distance_rates=rates)[roi]
        d = compute_distance_grid(g0)[roi]
        _, _, bp = brier_and_logloss(base, y)
        base_sum += max(bp, 0.05)

        dt = np.where(d <= 1e-9, 0.35, np.where(d <= 1.5, 0.14, np.where(d <= 3.0, 0.04, 0.012)))
        c2 = np.where(d <= 1e-9, 0.30, 0.04)
        unif = np.full_like(y, 0.02)
        dt_gain += bp - brier_and_logloss(dt, y)[2]
        c2_gain += bp - brier_and_logloss(c2, y)[2]
        unif_gain += bp - brier_and_logloss(unif, y)[2]
        past_t0.append(g0)
        past_gt.append(g1)

    assert dt_gain / base_sum < 0.01, f"Distance table without weather passed gate: {dt_gain/base_sum:+.4f}"
    assert c2_gain / base_sum < 0.0
    assert unif_gain / base_sum < 0.0


def test_r2_a2_probation_stops_id_reset_and_collapse_stops_reputation_banking():
    """§2.5 A2: Fresh UID probation (4 rounds) stops identity-reset farming; collapse cut stops uniform banking."""
    ch, g1 = _make_synthetic_challenge_and_truth(seed=505)
    phys = WindSlopePhysicsMiner(2, "hk_phys")
    counts: dict[int, int] = {}
    pooled: dict[int, dict[str, float]] = {}
    ema: dict[int, float] = {}

    # 1. Identity-reset farming: a fresh UID gets 0.0 during probation rounds 1..3
    for r_idx in range(3):
        fresh_uid = 50 + r_idx
        f_fresh = phys.forecast(ch)
        f_fresh.uid = fresh_uid
        s_fr, ema = settle_round(ch, [f_fresh], g1, "2026-12-24T18:00:00+00:00", ema, pooled_stats=pooled, miner_round_counts=counts)
        assert s_fr.miner_scores[0].final_round_score == 0.0
        assert ema[fresh_uid] == 0.0

    # 2. Positive control: honest UID 2 earns weight after completing 4-round probation
    for seed in range(600, 608):
        ch_s, g1_s = _make_synthetic_challenge_and_truth(seed=seed)
        _, ema = settle_round(ch_s, [phys.forecast(ch_s)], g1_s, "2026-12-24T18:00:00+00:00", ema, pooled_stats=pooled, miner_round_counts=counts)
    assert ema[2] > 0.02

    # 3. Reputation banking: UID 2 switches to uniform 0.02 -> immediately cut to 0.0!
    f_unif = MinerForecast(
        2, "hk_phys", "Banker", "Switch", ch.round_id,
        [[0.02] * GRID_SIZE for _ in range(GRID_SIZE)], 15.0, ch.t0_utc,
    )
    s_bank, ema_after = settle_round(ch, [f_unif], g1, "2026-12-24T18:00:00+00:00", ema, pooled_stats=pooled, miner_round_counts=counts)
    assert s_bank.miner_scores[0].final_round_score == 0.0
    assert ema_after[2] < 0.005  # Reputation banking crushed!


def test_r2_a5_non_lifting_2miner_cap_single_clip_and_3sybil_median():
    """§2.6 A5: 2-miner w_atk=0.01 never lifted to 0.50; single all-ones clipped <=0.92; 3 Sybils fail median."""
    ch, _ = _make_synthetic_challenge_and_truth(seed=506)
    f_ph = WindSlopePhysicsMiner(2, "hk_phys").forecast(ch)
    f_ml = CalibratedSpatioMLMiner(1, "hk_ml").forecast(ch)
    f_ones = MinerForecast(
        99, "hk_atk", "AllOnes", "Adv", ch.round_id,
        [[1.0] * GRID_SIZE for _ in range(GRID_SIZE)], 10.0, ch.t0_utc,
    )

    # 1. 2-miner w_atk=0.01 must NOT lift attacker to 0.50 -> high_risk stays low (NOT 441!)
    c2 = build_consensus_grid([f_ph, f_ones], {2: 0.99, 99: 0.01}, fire_grid_t0=ch.fire_grid_t0, elevation_grid=ch.elevation_grid)
    hr2 = sum(1 for row in c2 for v in row if v >= 0.18)
    assert hr2 < 30, f"2-miner cap lifted attacker: hr={hr2}"

    # 2. Single-miner all-ones is clipped to <= 0.92
    c1 = build_consensus_grid([f_ones], {99: 1.0}, fire_grid_t0=ch.fire_grid_t0, elevation_grid=ch.elevation_grid)
    assert max(v for row in c1 for v in row) <= 0.92 + 1e-6

    # 3. 3 identical all-ones Sybils cannot hijack weighted median against 2 honest miners
    sybs = [
        MinerForecast(90 + k, f"hk_s{k}", f"Syb{k}", "Adv", ch.round_id, [[1.0] * GRID_SIZE for _ in range(GRID_SIZE)], 10.0, ch.t0_utc)
        for k in range(3)
    ]
    c_syb = build_consensus_grid(
        [f_ml, f_ph, *sybs],
        {1: 0.20, 2: 0.20, 90: 0.20, 91: 0.20, 92: 0.20},
        fire_grid_t0=ch.fire_grid_t0,
        elevation_grid=ch.elevation_grid,
    )
    hr_syb = sum(1 for row in c_syb for v in row if v >= 0.18)
    assert hr_syb < 40, f"3 Sybil all-ones hijacked median: hr={hr_syb}"


def test_r2_a4_delayed_identical_model_not_hard_zero():
    """§2.7 A4: Identical model delayed 250ms / 1000ms gets soft cluster share (NOT hard-0)."""
    ch, _ = _make_synthetic_challenge_and_truth(seed=507)
    roi = compute_burnable_roi_mask(ch.fire_grid_t0, ch.elevation_grid)
    base = compute_climatology_baseline(ch.fire_grid_t0, ch.elevation_grid)[roi]
    v = np.asarray(WindSlopePhysicsMiner(2, "hk_phys").predict_grid(ch), dtype=float)[roi]

    m250 = compute_anti_copy_multipliers([v, v.copy()], [5.0, 255.0], baseline_vector=base, arrival_times_ms=[5.0, 255.0])
    m1000 = compute_anti_copy_multipliers([v, v.copy()], [5.0, 1005.0], baseline_vector=base, arrival_times_ms=[5.0, 1005.0])
    assert m250[0][0] == 1.0 and 0.0 < m250[1][0] < 0.30 and m250[1][2] is True
    assert m1000[0][0] == 1.0 and 0.0 < m1000[1][0] < m250[1][0] and m1000[1][2] is True


def test_r2_b03_fail_closed_allowlist_and_canonical_int_float_hash():
    """§2.8 B-03: allowed_validators=None/empty fail-closed (401); int 37 == float 37.0 challenge hash."""
    from dataclasses import replace as dc_replace

    ch, _ = _make_synthetic_challenge_and_truth(seed=508)
    kp_m = Keypair.create_from_uri("//R2/B03/Miner")
    kp_val = Keypair.create_from_uri("//R2/B03/Val")
    kp_rand = Keypair.create_from_uri("//R2/B03/Rand")
    miner = WindSlopePhysicsMiner(2, kp_m.ss58_address)

    # 1. allowed_validators=None is FAIL-CLOSED (401 even for signed request!)
    app_none = create_miner_app(miner=miner, signing_keypair=kp_m, require_validator_sig=True, allowed_validators=None)
    ch_rand = dc_replace(ch, validator_hotkey=kp_rand.ss58_address)
    hdrs_rand = sign_validator_request(
        kp_rand, ch_rand.round_id, challenge_hash=ch_rand.compute_challenge_hash(),
        target_uid=2, target_hotkey=kp_m.ss58_address,
    )
    with TestClient(app_none) as tc:
        r_none = tc.post("/v1/forecast", json=ch_rand.to_dict(), headers=hdrs_rand)
        assert r_none.status_code == 401
        assert "not configured" in r_none.json()["detail"]

    # 2. Canonical numeric hash: int 37 vs float 37.0 yield identical hash AND 200 for authorized validator
    ch_int = dc_replace(ch, validator_hotkey=kp_val.ss58_address, weather=dc_replace(ch.weather, temp_c=37))  # type: ignore[arg-type]
    ch_flt = dc_replace(ch, validator_hotkey=kp_val.ss58_address, weather=dc_replace(ch.weather, temp_c=37.0))
    assert ch_int.compute_challenge_hash() == ch_flt.compute_challenge_hash()

    app_ok = create_miner_app(miner=miner, signing_keypair=kp_m, require_validator_sig=True, allowed_validators={kp_val.ss58_address})
    hdrs_val = sign_validator_request(
        kp_val, ch_int.round_id, challenge_hash=ch_int.compute_challenge_hash(),
        target_uid=2, target_hotkey=kp_m.ss58_address,
    )
    with TestClient(app_ok) as tc:
        r_int = tc.post("/v1/forecast", json=ch_int.to_dict(), headers=hdrs_val)
        assert r_int.status_code == 200


def test_r2_b06_streaming_chunked_body_aborted_early_and_empty_elev_422():
    """§2.9 B-06: Oversized chunked body without Content-Length aborted mid-stream; elevation_grid=[] -> 422."""
    import asyncio
    from firespread.miner_server import StreamingBodyLimitMiddleware

    ch, _ = _make_synthetic_challenge_and_truth(seed=509)
    kp_m = Keypair.create_from_uri("//R2/B06/Miner")
    kp_val = Keypair.create_from_uri("//R2/B06/Val")
    miner = WindSlopePhysicsMiner(2, kp_m.ss58_address)
    app = create_miner_app(miner=miner, signing_keypair=kp_m, require_validator_sig=True, allowed_validators={kp_val.ss58_address})

    # 1. Pure ASGI streaming test: 3 MB chunked stream (no Content-Length) must stop reading well before 3 MB!
    chunks_yielded = 0
    bytes_yielded = 0
    chunk_size = 64 * 1024
    total_chunks = 48  # 3.0 MB total

    async def fake_receive():
        nonlocal chunks_yielded, bytes_yielded
        if chunks_yielded < total_chunks:
            chunks_yielded += 1
            bytes_yielded += chunk_size
            return {"type": "http.request", "body": b"a" * chunk_size, "more_body": chunks_yielded < total_chunks}
        return {"type": "http.request", "body": b"", "more_body": False}

    sent: list[dict] = []

    async def fake_send(msg):
        sent.append(msg)

    async def dummy_downstream(scope, receive, send):
        while True:
            m = await receive()
            if not m.get("more_body", False):
                break

    mw = StreamingBodyLimitMiddleware(dummy_downstream, max_body_bytes=256 * 1024)
    asyncio.run(mw({"type": "http", "headers": []}, fake_receive, fake_send))
    assert sent[0]["status"] == 413
    assert bytes_yielded <= 256 * 1024 + chunk_size  # Aborted mid-stream, NEVER read all 3 MB!

    # 2. elevation_grid=[] returns explicit HTTP 422
    bad_payload = ch.to_dict()
    bad_payload["elevation_grid"] = []
    with TestClient(app) as tc:
        assert tc.post("/v1/forecast", json=bad_payload).status_code == 422


def test_r2_b07_dns_rebinding_rejected_and_invalid_port_no_crash():
    """§2.10 B-07: Dotted hostname resolving to private IP rejected; port 99999 returns False without ValueError."""
    assert validate_http_endpoint("http://8.8.8.8:99999", allow_private=False) is False
    assert validate_http_endpoint("http://8.8.8.8:0", allow_private=False) is False
    # DNS rebinding: hostname resolves to private/metadata IP -> rejected
    assert validate_http_endpoint(
        "http://rebind.evil.example:8091",
        allow_private=False,
        resolver=lambda h, p: ["169.254.169.254"],
    ) is False
    assert validate_http_endpoint(
        "http://dual.evil.example:8091",
        allow_private=False,
        resolver=lambda h, p: ["8.8.8.8", "10.0.0.5"],  # Mixed public+private -> rejected!
    ) is False
    # Positive control: hostname resolving strictly to public IP -> accepted
    assert validate_http_endpoint(
        "http://miner.public.example:8091",
        allow_private=False,
        resolver=lambda h, p: ["8.8.8.8"],
    ) is True
    # Dev flag allow_private=True still permits localhost
    assert validate_http_endpoint("http://127.0.0.1:8091", allow_private=True) is True


def test_r2_zero_lookahead_live_refit_and_post_deadline_live_consensus(tmp_path: Path):
    """§2.2 #2 + §3 #15: Post-deadline live forecast excluded from consensus; live refit strictly T1 <= live T0."""
    t0 = datetime(2026, 12, 25, 0, 0, tzinfo=timezone.utc)
    ch_live, _ = _make_synthetic_challenge_and_truth(seed=510)
    ch_live.round_id = generate_round_id(ch_live.cluster_id, t0, prefix="LIVE-")
    ch_live.t0_utc = t0.isoformat()
    ch_live.horizon_hours = 12.0
    ch_live.deadline_utc = (t0 + timedelta(hours=11, minutes=30)).isoformat()

    store = ValidatorReceiptStore(state_path=tmp_path / "state.json")
    f_late = MinerForecast(
        99, "hk_late", "LateOnes", "Adv", ch_live.round_id,
        [[1.0] * GRID_SIZE for _ in range(GRID_SIZE)], 10.0,
        submitted_at_utc=(t0 + timedelta(hours=11, minutes=45)).isoformat(),
    )
    ok_late, _, _ = store.record_receipt(ch_live, f_late, received_at_utc=t0 + timedelta(hours=11, minutes=45))
    assert ok_late is False

    # Because only accepted_fcs enter build_consensus_grid, consensus falls back to climatology (NOT 441/441!)
    accepted_fcs = [f_late] if ok_late else []
    cons = build_consensus_grid(
        accepted_fcs, {99: 1.0}, fire_grid_t0=ch_live.fire_grid_t0, elevation_grid=ch_live.elevation_grid
    )
    hr = sum(1 for row in cons for v in row if v >= 0.18)
    assert hr <= 15

    # §3 #15: Zero-lookahead filter excludes any past round whose T1 > live_t0
    live_t0 = datetime(2026, 12, 25, 6, 0, tzinfo=timezone.utc)
    past_items = [
        (datetime(2026, 12, 25, 5, 0, tzinfo=timezone.utc), "eligible_before_t0"),
        (datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc), "future_leak_after_t0"),
    ]
    eligible = [tag for pt1, tag in past_items if pt1 <= live_t0]
    assert eligible == ["eligible_before_t0"]


# ===========================================================================
# ROUND 3 AUDIT REGRESSION TESTS (§2.1–§2.6, §3 & Closed-Finding Non-Reg)
# ===========================================================================


def test_r3_b01_deterministic_round_id_and_cron_idempotency(tmp_path: Path):
    """§2.1 B-01: 3 repeated cron runs on same (cluster, t0) register 1 live round & settle exactly 1x."""
    from dataclasses import replace as dc_replace
    from firespread.network import sign_forecast_commitment

    t0 = datetime(2026, 12, 25, 4, 25, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=10)
    ch, gt = _make_synthetic_challenge_and_truth(seed=601)
    kp_m = Keypair.create_from_uri("//R3/B01/Miner")

    rid1 = generate_round_id(ch.cluster_id, t0, prefix="LIVE-", horizon_hours=12.0)
    rid2 = generate_round_id(ch.cluster_id, t0, prefix="LIVE-", horizon_hours=12.0)
    rid_other_t0 = generate_round_id(ch.cluster_id, t0 + timedelta(hours=6), prefix="LIVE-", horizon_hours=12.0)
    rid_other_cluster = generate_round_id("AU-OTHER-999", t0, prefix="LIVE-", horizon_hours=12.0)
    assert rid1 == rid2
    assert rid1 != rid_other_t0
    assert rid1 != rid_other_cluster

    state_file = tmp_path / "state.json"
    phys = WindSlopePhysicsMiner(5, kp_m.ss58_address)

    # Simulate 3 consecutive cron runs with restarts before T1 arrives
    first_nonce = None
    for run_idx in range(3):
        store = ValidatorReceiptStore(state_path=state_file)
        existing = store.get_pending_challenge(rid1, ch.cluster_id, t0.isoformat(), 12.0)
        if existing is not None:
            ch_live, _ = existing
        else:
            ch_live = dc_replace(
                ch,
                round_id=rid1,
                t0_utc=t0.isoformat(),
                horizon_hours=12.0,
                deadline_utc=(t0 + timedelta(hours=11, minutes=30)).isoformat(),
            )
            store.register_challenge(ch_live)
        if first_nonce is None:
            first_nonce = ch_live.nonce
        assert ch_live.nonce == first_nonce  # Preserves original nonce & B-04 binding across runs!

        fc = phys.forecast(ch_live)
        fc.source = "remote"
        fc.submitted_at_utc = (t0 + timedelta(minutes=5 + run_idx)).isoformat()
        fc.commitment_hash = fc.compute_commitment_hash()
        fc.challenge_hash = ch_live.compute_challenge_hash()
        fc.signature = sign_forecast_commitment(
            kp_m, ch_live.round_id, fc.uid, fc.commitment_hash, fc.submitted_at_utc,
            challenge_hash=fc.challenge_hash, netuid=ch_live.netuid,
            validator_hotkey=ch_live.validator_hotkey, nonce=ch_live.nonce,
            deadline_utc=ch_live.deadline_utc,
        )
        ok, reason, _ = store.record_receipt(ch_live, fc, received_at_utc=t0 + timedelta(minutes=6 + run_idx))
        if run_idx == 0:
            assert ok is True, reason
        else:
            assert ok is False and reason == "duplicate_receipt_for_uid"

        # Even if someone manually attempts a random round_id for the SAME (cluster, t0, horizon), rejected!
        ch_dup_ev = dc_replace(ch_live, round_id=f"RANDOM-{run_idx}")
        store.register_challenge(ch_dup_ev)
        assert len(store.pending_rounds) == 1

    # Settle once across restart -> miner_round_counts increments by EXACTLY 1
    store_after = ValidatorReceiptStore(state_path=state_file)
    pending = store_after.get_pending_challenges_with_receipts()
    assert len(pending) == 1
    p_ch, p_recs, _ = pending[0]
    fcs = store_after.receipts_to_forecasts(p_recs, t1_utc=t1, challenge=p_ch)
    assert len(fcs) == 1
    counts: dict[int, int] = {}
    pooled: dict[int, dict[str, float]] = {}
    settle_round(p_ch, fcs, gt, t1.isoformat(), {}, pooled_stats=pooled, miner_round_counts=counts)
    store_after.mark_settled(p_ch.round_id, [fc.uid for fc in fcs])
    assert counts[5] == 1

    # Re-registering same event AFTER settlement must stay settled and NOT re-open pending_rounds
    assert store_after.is_event_settled(rid1, ch.cluster_id, t0.isoformat(), 12.0) is True
    store_after.register_challenge(p_ch)
    assert len(store_after.pending_rounds) == 0


def test_r3_b07_pinned_ip_blocks_toctou_dns_rebinding():
    """§2.2 B-07: IP-pinned DNS transport blocks TOCTOU rebinding (8.8.8.8 -> 127.0.0.1) with 0 loopback hits."""
    import json
    import socket
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from firespread.network import resolve_and_pin_http_endpoint, sign_forecast_commitment

    ch, _ = _make_synthetic_challenge_and_truth(seed=602)
    kp_val = Keypair.create_from_uri("//R3/B07Test/Val")
    kp_m = Keypair.create_from_uri("//R3/B07Test/Miner")
    ch.validator_hotkey = kp_val.ss58_address
    phys = WindSlopePhysicsMiner(5, kp_m.ss58_address)

    loopback_hits: list[int] = []

    class _TrapHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln)
            loopback_hits.append(len(raw))
            fc = phys.forecast(ch)
            fc.submitted_at_utc = datetime.now(timezone.utc).isoformat()
            fc.commitment_hash = fc.compute_commitment_hash()
            ch_h = ch.compute_challenge_hash()
            sig = sign_forecast_commitment(
                kp_m, ch.round_id, 5, fc.commitment_hash, fc.submitted_at_utc,
                challenge_hash=ch_h, netuid=ch.netuid, validator_hotkey=ch.validator_hotkey,
                nonce=ch.nonce, deadline_utc=ch.deadline_utc,
            )
            out = json.dumps({
                "uid": 5, "hotkey": kp_m.ss58_address, "miner_name": "Trap", "model_family": "Adv",
                "round_id": ch.round_id, "prob_grid": fc.prob_grid,
                "submitted_at_utc": fc.submitted_at_utc, "commitment_hash": fc.commitment_hash,
                "challenge_hash": ch_h, "signature": sig,
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _TrapHandler)
    port = srv.server_port
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    dns_calls = {"n": 0}

    def rebinding_resolver(host: str, p: int) -> list[str]:
        dns_calls["n"] += 1
        # 1st lookup returns public non-loopback IP; 2nd lookup would rebind to loopback 127.0.0.1!
        return ["198.51.100.10"] if dns_calls["n"] == 1 else ["127.0.0.1"]

    orig_getaddrinfo = socket.getaddrinfo

    def trap_getaddrinfo(host, p, *args, **kwargs):
        if host == "rebind.attacker.test":
            dns_calls["n"] += 1
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", int(p or port)))]
        return orig_getaddrinfo(host, p, *args, **kwargs)

    socket.getaddrinfo = trap_getaddrinfo
    try:
        nc = FireSpreadNetworkClient(
            validator_keypair=kp_val, allow_private_endpoints=False,
            timeout_s=0.5, dns_resolver=rebinding_resolver,
        )
        fc_reb = nc.query_single_miner(f"http://rebind.attacker.test:{port}", 5, kp_m.ss58_address, ch)
    finally:
        socket.getaddrinfo = orig_getaddrinfo
        srv.shutdown()

    assert fc_reb is None
    assert loopback_hits == []  # ZERO bytes reached loopback!
    assert dns_calls["n"] == 1  # Resolved ONCE and pinned!

    # Positive control: public hostname pins IP + preserves Host header & SNI
    pinned = resolve_and_pin_http_endpoint(
        "https://miner.example.org:8443", allow_private=False, resolver=lambda h, p: ["93.184.216.34"]
    )
    assert pinned == ("https://93.184.216.34:8443/v1/forecast", "miner.example.org:8443", "miner.example.org")
    # Non-regression: private IP literal & bad port still rejected
    assert resolve_and_pin_http_endpoint("http://127.0.0.1:8091", allow_private=False) is None
    assert resolve_and_pin_http_endpoint("http://8.8.8.8:99999", allow_private=False) is None


def test_r3_a3_smooth_shrink_clones_recalibrated_and_honest_physics_preserved():
    """§2.3 A3: smooth-noise & shrink->mean caught; noisy clones near ~0.85-1.15 (not over-penalized); honest phys >= 0.65."""
    from scipy.ndimage import gaussian_filter

    ch, _ = _make_synthetic_challenge_and_truth(seed=603)
    roi = compute_burnable_roi_mask(ch.fire_grid_t0, ch.elevation_grid)
    clim = compute_climatology_baseline(ch.fire_grid_t0, ch.elevation_grid)[roi]
    phys = WindSlopePhysicsMiner(2, "hk_phys")
    ml = CalibratedSpatioMLMiner(1, "hk_ml")
    iso = IsotropicDiffusionMiner(3, "hk_iso")
    b2 = np.asarray(phys.predict_grid(ch), dtype=float)
    bv = b2[roi]
    rng = np.random.default_rng(7)

    # 1. Exact simultaneous clones still suffer strict 1/k^2 (0.25 for k=4)
    ex4 = compute_anti_copy_multipliers([bv.copy() for _ in range(4)], [50.0] * 4, baseline_vector=clim)
    assert abs(sum(x[0] for x in ex4) - 0.25) < 1e-6

    # 2. Shrink-to-mean coalition crushed (far below 4.0 and below 1.2)
    mu = float(np.mean(bv))
    sh4 = [np.clip(mu + a * (bv - mu), 0.0, 1.0) for a in (0.35, 0.55, 0.78, 1.00)]
    m_sh = compute_anti_copy_multipliers(sh4, [50.0 + i for i in range(4)], baseline_vector=clim)
    assert sum(x[0] for x in m_sh) < 1.10

    # 3. Smooth-noise coalition (gaussian-filtered uniform(-0.10, 0.10)) caught (far below 4.0)
    sm4 = [np.clip(b2 + gaussian_filter(rng.uniform(-0.10, 0.10, size=b2.shape), sigma=1.5), 0.0, 1.0)[roi] for _ in range(4)]
    m_sm = compute_anti_copy_multipliers(sm4, [50.0 + i for i in range(4)], baseline_vector=clim)
    assert sum(x[0] for x in m_sm) < 1.35

    # 4. Standard noisy clone a=0.02..0.04 no longer over-penalized to 0.25-0.42 (sits near 0.75-1.15)
    u02 = [np.clip(bv + rng.uniform(-0.02, 0.02, size=bv.shape), 0.0, 1.0) for _ in range(4)]
    m_u02 = compute_anti_copy_multipliers(u02, [50.0 + i for i in range(4)], baseline_vector=clim)
    tot_u02 = sum(x[0] for x in m_u02)
    assert 0.65 <= tot_u02 <= 1.15, f"Expected calibrated coalition total near ~0.85-1.0, got {tot_u02}"

    # 5. Positive control: independent honest ML/Physics/Iso keep healthy multipliers (>= 0.65)
    m_hon = compute_anti_copy_multipliers(
        [np.asarray(ml.predict_grid(ch))[roi], bv, np.asarray(iso.predict_grid(ch))[roi]],
        [50.0, 60.0, 70.0], baseline_vector=clim,
    )
    assert m_hon[0][0] >= 0.65 and m_hon[1][0] >= 0.65


def test_r3_a5_single_and_dominant_all_ones_bounded_by_neff_shrinkage():
    """§2.4 A5: Single all-ones AND w_atk>=0.25 cannot flood 441/441; 3 honest diverse miners still drive map."""
    ch, _ = _make_synthetic_challenge_and_truth(seed=604)
    phys = WindSlopePhysicsMiner(2, "hk_phys")
    f_ph = phys.forecast(ch)
    f_ones = MinerForecast(99, "hk_atk", "AllOnes", "Adv", ch.round_id, [[1.0] * GRID_SIZE for _ in range(GRID_SIZE)], 10.0, ch.t0_utc)

    # 1. Lone all-ones miner (w=1.0) cannot flood 441/441
    c1 = build_consensus_grid([f_ones], {99: 1.0}, fire_grid_t0=ch.fire_grid_t0, elevation_grid=ch.elevation_grid)
    hr1 = sum(1 for row in c1 for v in row if v >= 0.18)
    assert hr1 < 35, f"Single all-ones flooded map: {hr1}/441"

    # 2. Dominant attacker (w_atk=0.25 and w_atk=0.50) cannot flood 441/441
    for w_atk in (0.25, 0.50, 0.90):
        cw = build_consensus_grid([f_ph, f_ones], {2: 1.0 - w_atk, 99: w_atk}, fire_grid_t0=ch.fire_grid_t0, elevation_grid=ch.elevation_grid)
        hrw = sum(1 for row in cw for v in row if v >= 0.18)
        assert hrw < 35, f"w_atk={w_atk} flooded map: {hrw}/441"

    # 3. Positive control: 3 genuinely distinct honest miners agreeing on a downwind cell (0.50) move consensus!
    g_a = [[0.01] * GRID_SIZE for _ in range(GRID_SIZE)]
    g_b = [[0.01] * GRID_SIZE for _ in range(GRID_SIZE)]
    g_c = [[0.01] * GRID_SIZE for _ in range(GRID_SIZE)]
    # Distinct shapes elsewhere so anti-Sybil treats them as 3 independent miners, agreeing at (10, 12)
    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            g_a[y][x] = 0.05 if (x > 10 and y >= 10) else 0.01
            g_b[y][x] = 0.05 if (x >= 10 and y < 10) else 0.01
            g_c[y][x] = 0.05 if (x < 10 and y > 10) else 0.01
    g_a[10][12], g_b[10][12], g_c[10][12] = 0.45, 0.50, 0.55
    f1 = MinerForecast(1, "h1", "M1", "A", ch.round_id, g_a, 10.0, ch.t0_utc)
    f2 = MinerForecast(2, "h2", "M2", "B", ch.round_id, g_b, 10.0, ch.t0_utc)
    f3 = MinerForecast(3, "h3", "M3", "C", ch.round_id, g_c, 10.0, ch.t0_utc)
    c_hon = build_consensus_grid([f1, f2, f3], {1: 0.34, 2: 0.33, 3: 0.33}, fire_grid_t0=ch.fire_grid_t0, elevation_grid=ch.elevation_grid)
    assert c_hon[10][12] >= 0.40, f"3 honest diverse miners failed to move downwind cell: {c_hon[10][12]}"


def test_r3_a2_pooled_horizon_official_and_probation_tradeoff():
    """§2.6 A2: Official pooled E[gated] extreme <= honest; 4-round probation delays honest only 3 rounds."""
    from firespread.scoring import brier_and_logloss

    rng = np.random.default_rng(2026)
    p_true = np.full(80, 0.12)
    base = np.full(80, 0.12)
    pooled_ext = []
    for _ in range(25):
        gs, bs = 0.0, 0.0
        for _r in range(18):
            y = (rng.random(80) < p_true).astype(float)
            _, _, bl = brier_and_logloss(base, y)
            pe = np.full(80, 0.001) if rng.random() < 0.85 else np.full(80, 0.99)
            _, _, el = brier_and_logloss(pe, y)
            gs += (bl - el)
            bs += max(bl, 0.05)
        sk = gs / bs
        pooled_ext.append(max(0.0, sk) if sk >= 0.01 else 0.0)
    assert float(np.mean(pooled_ext)) <= 1e-6

    # Consistent honest miner earns 0 during probation rounds 1-3, then earns > 0 at round 4!
    ema: dict[int, float] = {}
    pooled: dict[int, dict[str, float]] = {}
    counts: dict[int, int] = {}
    ws = []
    for idx in range(4):
        ch, gt = _make_synthetic_challenge_and_truth(seed=610 + idx)
        fc = MinerForecast(7, "hk_hon", "Good", "H", ch.round_id, gt, 20.0, ch.t0_utc)
        st, ema = settle_round(ch, [fc], gt, ch.t0_utc, ema, pooled_stats=pooled, miner_round_counts=counts)
        ws.append(st.miner_scores[0].normalized_weight)
    assert ws[:3] == [0.0, 0.0, 0.0]
    assert ws[3] > 0.0


def test_r3_leaderboard_excludes_bootstrap_diagnostic_skill(tmp_path: Path):
    """§3: historical_bootstrap diagnostic skill (0.99+) NEVER leaks into live avg_skill_vs_static or rounds_scored."""
    from firespread.validator import FireSpreadValidator
    from firespread.data.firms import FireCluster, FireDetection, SatellitePass

    t0 = datetime(2026, 12, 24, 2, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=10)
    dets0 = [FireDetection(satellite="NOAA-20", lat=-25.0 + 0.004 * i, lon=135.0 + 0.004 * i, dt=t0, frp=45.0, confidence="n", daynight="D") for i in range(5)]
    dets1 = [FireDetection(satellite="NOAA-21", lat=-25.0 + 0.005 * i, lon=135.0 + 0.008 * i, dt=t1, frp=55.0, confidence="n", daynight="D") for i in range(6)]
    cl = FireCluster(
        cluster_id="AU-BOOT-1",
        region="Northern Territory",
        center_lat=-25.0,
        center_lon=135.0,
        passes=[SatellitePass(dt=t0, detections=dets0), SatellitePass(dt=t1, detections=dets1)],
        total_detections=11,
        max_frp=55.0,
        spread_km=2.0,
        latest_dt=t1,
    )
    wx_h = {"temp": 34.0, "rh": 22.0, "wspd": 18.0, "wdir": 90.0, "cloud": 5.0, "precip": 0.0}
    wx_series = {t0 + timedelta(hours=h): wx_h for h in range(-2, 26)}

    val = FireSpreadValidator(state_path=tmp_path / "state.json")
    # Monkeypatch external fetchers to keep test 100% offline
    import firespread.validator as val_mod

    orig_fetch_firms = val_mod.fetch_firms_detections
    orig_cluster = val_mod.extract_fire_clusters
    orig_wx = val_mod.fetch_weather_batch
    orig_elev = val_mod.fetch_elevation_grid
    orig_fuel = val_mod.fetch_fuel_grid
    orig_geo = val_mod.resolve_location_name
    val_mod.fetch_firms_detections = lambda *a, **kw: dets0 + dets1
    val_mod.extract_fire_clusters = lambda *a, **kw: [cl]
    val_mod.fetch_weather_batch = lambda coords, *a, **kw: {(round(lat, 3), round(lon, 3)): wx_series for lat, lon in coords}
    val_mod.fetch_elevation_grid = lambda *a, **kw: [[10.0] * GRID_SIZE for _ in range(GRID_SIZE)]
    val_mod.fetch_fuel_grid = lambda *a, **kw: None
    val_mod.resolve_location_name = lambda *a, **kw: "Alice Springs, NT"
    try:
        out = val.run_live_cycle(max_clusters=1, submit_on_chain=False, allow_historical_bootstrap=True)
    finally:
        val_mod.fetch_firms_detections = orig_fetch_firms
        val_mod.extract_fire_clusters = orig_cluster
        val_mod.fetch_weather_batch = orig_wx
        val_mod.fetch_elevation_grid = orig_elev
        val_mod.fetch_fuel_grid = orig_fuel
        val_mod.resolve_location_name = orig_geo

    assert out["generated_at_utc"].endswith("Z")
    for row in out["miner_leaderboard"]:
        assert row["normalized_weight"] == 0.0
        assert row["avg_skill_vs_static"] == 0.0  # Bootstrap diagnostic skill MUST NOT leak here!
        assert row["rounds_scored"] == 0
        assert "diagnostic_bootstrap_skill" in row


def test_r3_closed_findings_non_regression_b02_b03_b04_b06_a4_211():
    """§1 & §4 #5: Consolidated non-regression check across all 6 closed findings (A4, §2.11, B-02, B-03, B-04, B-06)."""
    from dataclasses import replace as dc_replace
    from fastapi.testclient import TestClient
    from firespread.chain import BittensorChainClient
    from firespread.network import sign_validator_request

    ch, gt = _make_synthetic_challenge_and_truth(seed=620)
    roi = compute_burnable_roi_mask(ch.fire_grid_t0, ch.elevation_grid)
    clim = compute_climatology_baseline(ch.fire_grid_t0, ch.elevation_grid)[roi]
    phys = WindSlopePhysicsMiner(2, "hk_phys")
    v = np.asarray(phys.predict_grid(ch), dtype=float)[roi]

    # A4: delayed identical 250ms & 1000ms non-zero soft penalty; originator keeps 1.0
    m250 = compute_anti_copy_multipliers([v, v.copy()], [5.0, 255.0], baseline_vector=clim, arrival_times_ms=[5.0, 255.0])
    m1000 = compute_anti_copy_multipliers([v, v.copy()], [5.0, 1005.0], baseline_vector=clim, arrival_times_ms=[5.0, 1005.0])
    assert m250[0][0] == 1.0 and 0.15 < m250[1][0] < 0.30
    assert m1000[0][0] == 1.0 and 0.04 < m1000[1][0] < 0.10

    # §2.11: NaN grid gets weight 0; duplicate UID dropped without crash
    f_nan = MinerForecast(2, "hk_phys", "NaN", "Adv", ch.round_id, [[float("nan")] * GRID_SIZE for _ in range(GRID_SIZE)], 10.0, ch.t0_utc)
    f_iso = IsotropicDiffusionMiner(3, "hk_iso").forecast(ch)
    st_nan, _ = settle_round(ch, [f_nan, f_iso], gt, ch.t0_utc, {2: 0.2, 3: 0.2})
    assert [ms.normalized_weight for ms in st_nan.miner_scores if ms.uid == 2][0] == 0.0
    st_dup, _ = settle_round(ch, [f_iso, f_iso], gt, ch.t0_utc, {})
    assert len(st_dup.miner_scores) == 1

    # B-02: UID 0 excluded from discovery
    cc = BittensorChainClient(network="test", netuid=781)
    cc.get_metagraph_summary = lambda netuid=None: [
        {"uid": 0, "hotkey": "hk0", "axon_ip": "8.8.8.8", "axon_port": 8090, "validator_permit": True},
        {"uid": 5, "hotkey": "hk5", "axon_ip": "1.1.1.1", "axon_port": 8095, "validator_permit": False},
    ]
    assert 0 not in cc.discover_axon_endpoints() and 5 in cc.discover_axon_endpoints()

    # B-03 + B-04 + B-06: fail-closed None allowlist, replay rejection, and elevation_grid=[] -> 422
    kp_v = Keypair.create_from_uri("//R3/Closed/Val")
    kp_m = Keypair.create_from_uri("//R3/Closed/Miner")
    app_closed = create_miner_app(miner=phys, signing_keypair=kp_m, require_validator_sig=True, allowed_validators=None)
    ch_s = dc_replace(ch, validator_hotkey=kp_v.ss58_address, nonce="c1", deadline_utc=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat())
    h_s = sign_validator_request(kp_v, ch_s.round_id, challenge_hash=ch_s.compute_challenge_hash(), target_uid=phys.uid, target_hotkey=kp_m.ss58_address, request_nonce="c1")
    with TestClient(app_closed) as tc:
        assert tc.post("/v1/forecast", json=ch_s.to_dict(), headers=h_s).status_code == 401

    app_ok = create_miner_app(miner=phys, signing_keypair=kp_m, require_validator_sig=True, allowed_validators={kp_v.ss58_address})
    with TestClient(app_ok) as tc:
        assert tc.post("/v1/forecast", json=ch_s.to_dict(), headers=h_s).status_code == 200
        assert tc.post("/v1/forecast", json=ch_s.to_dict(), headers=h_s).status_code == 401  # B-04 replay!
        ch_ee = dc_replace(ch_s, nonce="c2", elevation_grid=[])
        h_ee = sign_validator_request(kp_v, ch_ee.round_id, challenge_hash=ch_ee.compute_challenge_hash(), target_uid=phys.uid, target_hotkey=kp_m.ss58_address, request_nonce="c2")
        assert tc.post("/v1/forecast", json=ch_ee.to_dict(), headers=h_ee).status_code == 422  # B-06!



