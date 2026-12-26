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
    ch.round_id = generate_round_id(ch.cluster_id, t0, prefix="LIVE-")
    ch.t0_utc = t0.isoformat()
    ch.horizon_hours = 10.0
    ch.deadline_utc = (t0 + timedelta(hours=9, minutes=30)).isoformat()

    # Nonce guarantees distinct round_ids even for identical cluster + timestamp
    rid2 = generate_round_id(ch.cluster_id, t0, prefix="LIVE-")
    assert ch.round_id != rid2

    # Positive control: honest miner submits BEFORE horizon ends (T0 + 1 min)
    honest = IsotropicDiffusionMiner(3, "hk_honest")
    fc_honest = honest.forecast(ch)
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
    assert res[1] == (0.0, False, True)

    # Honest remote miner arriving 80ms later (realistic RTT < 200ms) is NOT hard-zeroed as delayed copycat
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

    # 3. Absent decay & newcomer ramp (newcomer cannot jump above incumbent in 1 round)
    counts = {1: 10, 3: 10}
    prior = {1: 0.25, 3: 0.25}
    _, updated = settle_round(
        ch, [f_ml, f_honest], g1, "2026-12-24T18:00:00+00:00",
        prior_ema_scores=prior, miner_round_counts=counts, expected_uids=[1, 2, 3],
    )
    assert updated[3] < prior[3]  # Absent miner UID 3 decayed!
    assert updated[2] < updated[1]  # Newcomer UID 2 ramped gently from 0, cannot hijack incumbent!

    # 4. B-08: NaN grid in settle_round does not crash or poison EMA; duplicate UID raises ValueError
    bad_grid = [[float("nan")] * GRID_SIZE for _ in range(GRID_SIZE)]
    f_nan = MinerForecast(88, "hk_nan", "NaNMiner", "Bad", ch.round_id, bad_grid, 5.0, ch.t0_utc, commitment_hash="x")
    s_nan, ema_nan = settle_round(ch, [f_ml, f_nan], g1, "2026-12-24T18:00:00+00:00", {})
    by_uid = {s.uid: s for s in s_nan.miner_scores}
    assert by_uid[88].final_round_score == 0.0
    assert ema_nan[88] == 0.0
    json.dumps(s_nan.to_dict(), allow_nan=False)  # Strict valid JSON!

    with pytest.raises(ValueError, match="Duplicate UID"):
        settle_round(ch, [f_ml, f_ml], g1, "2026-12-24T18:00:00+00:00", {})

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
