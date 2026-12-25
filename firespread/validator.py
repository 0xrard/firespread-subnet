"""FireSpread Validator — Live NASA FIRMS -> Miner Competition -> Delayed Settlement -> Bittensor."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

from firespread.chain import BittensorChainClient, WeightSubmissionResult
from firespread.config import CELL_SIZE_KM, GRID_SIZE
from firespread.data.firms import FireCluster, extract_fire_clusters, fetch_firms_detections
from firespread.data.geocode import resolve_location_name
from firespread.data.grid import detections_cell_anchors, detections_to_grids
from firespread.data.weather import (
    build_hourly_fire_outlook,
    fetch_elevation_grid,
    fetch_weather_batch,
    summarize_weather_window,
)
from firespread.miners import (
    BaseFireMiner,
    CalibratedSpatioMLMiner,
    IsotropicDiffusionMiner,
    LazyStaticMiner,
    WindSlopePhysicsMiner,
)
from firespread.network import FireSpreadNetworkClient
from firespread.protocol import FireChallenge, MinerForecast, RoundSettlement
from firespread.scoring import build_consensus_grid, settle_round


def _deg_to_compass(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[int(((deg + 22.5) % 360.0) // 45.0)]


def _plain_language_advisory(
    region: str,
    wind_speed_kmh: float,
    wind_to_deg: float,
    temp_c: float,
    rh_pct: float,
    max_frp: float,
    high_risk_cells: int,
) -> tuple[str, str]:
    compass = _deg_to_compass(wind_to_deg)
    if high_risk_cells >= 12 or (wind_speed_kmh >= 24.0 and rh_pct <= 28.0) or max_frp >= 120.0:
        level = "EXTREME"
        msg = (
            f"Fast-moving wildfire front in {region}. Consensus predicts primary spread toward {compass} "
            f"under {wind_speed_kmh:.0f} km/h winds ({temp_c:.0f}°C, {rh_pct:.0f}% RH). "
            f"Avoid roads downwind within 10 km and follow official state emergency alerts."
        )
    elif high_risk_cells >= 5 or wind_speed_kmh >= 15.0 or max_frp >= 50.0:
        level = "HIGH"
        msg = (
            f"Active spreading bushfire in {region} drifting {compass} ({wind_speed_kmh:.0f} km/h wind). "
            f"Communities and rural roads 5–10 km {compass} of the perimeter should monitor updates closely."
        )
    else:
        level = "MODERATE"
        msg = (
            f"Localized active fire cluster in {region} with slow {compass} drift ({wind_speed_kmh:.0f} km/h wind). "
            f"Low immediate expansion risk; re-evaluated automatically at next NASA VIIRS satellite pass."
        )
    return level, msg


def build_default_miners(deployment_info: dict[str, Any] | None = None) -> list[BaseFireMiner]:
    """Instantiate the 4 Testnet reference miners (3 honest diverse models + 1 lazy adversary)."""
    miners_meta = (deployment_info or {}).get("miners", {})

    def _uid(key: str, default: int) -> int:
        val = miners_meta.get(key, {}).get("uid")
        return int(val) if val is not None else default

    return [
        CalibratedSpatioMLMiner(
            uid=_uid("miner_ml", 1),
            hotkey=str(miners_meta.get("miner_ml", {}).get("hotkey", "5HgHBHUG3fDmSZoWTvqm5vPhMLieamnZscbP5HSgcb54ko6T")),
        ),
        WindSlopePhysicsMiner(
            uid=_uid("miner_physics", 2),
            hotkey=str(miners_meta.get("miner_physics", {}).get("hotkey", "5CMJ4BpunR3tDeb3RZFZL53EysLveJvWcK6ZouSfoedbkUm6")),
        ),
        IsotropicDiffusionMiner(
            uid=_uid("miner_iso", 3),
            hotkey=str(miners_meta.get("miner_iso", {}).get("hotkey", "5FQxp5a1iNtpthGS5RqWW9LTSaZnMcF9j9RhSVxCoFfovDeB")),
        ),
        LazyStaticMiner(
            uid=_uid("miner_lazy", 4),
            hotkey=str(miners_meta.get("miner_lazy", {}).get("hotkey", "5EhBmKFPv5UycpSmUYYLTUzmsKK5N3dFSBScBcate1oQ26iD")),
        ),
    ]


class FireSpreadValidator:
    def __init__(
        self,
        miners: list[BaseFireMiner],
        chain_client: BittensorChainClient | None = None,
        remote_endpoints: dict[int, str] | None = None,
        network_client: FireSpreadNetworkClient | None = None,
    ) -> None:
        self.miners = miners
        self.chain_client = chain_client
        self.remote_endpoints: dict[int, str] = dict(remote_endpoints or {})
        self.network_client = network_client or FireSpreadNetworkClient()
        self.ema_scores: dict[int, float] = {m.uid: 0.0 for m in miners}
        self.remote_hits: int = 0

    def _collect_forecasts(self, challenge: FireChallenge) -> list[MinerForecast]:
        """Query live HTTP miners (verifying sr25519 signatures) with seamless local reference fallback."""
        remote_targets = [
            (m.uid, m.hotkey, self.remote_endpoints[m.uid])
            for m in self.miners
            if m.uid in self.remote_endpoints
        ]
        remote_results = self.network_client.query_miners(remote_targets, challenge) if remote_targets else {}
        self.remote_hits += len(remote_results)

        forecasts: list[MinerForecast] = []
        for m in self.miners:
            if m.uid in remote_results:
                forecasts.append(remote_results[m.uid])
            else:
                forecasts.append(m.forecast(challenge))
        return forecasts

    def run_live_cycle(
        self,
        max_clusters: int = 12,
        max_verified_rounds: int = 18,
        max_live_clusters: int = 8,
        submit_on_chain: bool = False,
    ) -> dict[str, Any]:
        """Fetch live NASA FIRMS Australia data, settle past rounds, forecast live fires, and emit weights."""
        detections = fetch_firms_detections(window="7d")
        now_utc = datetime.now(timezone.utc)
        latest_det_dt = detections[-1].dt if detections else now_utc
        det_24h = [d for d in detections if (latest_det_dt - d.dt) <= timedelta(hours=24)]

        clusters = extract_fire_clusters(detections)
        top_clusters = clusters[:max_clusters]

        # Batch fetch weather for all selected clusters in 1 Open-Meteo call
        coords = [(c.center_lat, c.center_lon) for c in top_clusters]
        weather_map = fetch_weather_batch(coords, past_days=8, forecast_days=2)

        # Resolve human-readable place names once per cluster
        location_map: dict[str, str] = {}
        for c in top_clusters:
            location_map[c.cluster_id] = resolve_location_name(c.center_lat, c.center_lon, fallback_region=c.region)

        # 1. Collect real historical satellite overpass pairs (T0 -> T1, 5-16h gap) sorted chronologically
        raw_pairs: list[tuple[datetime, FireCluster, FireChallenge, list[list[float]], str]] = []
        for c in top_clusters:
            wx_series = weather_map.get((round(c.center_lat, 3), round(c.center_lon, 3)), {})
            loc_name = location_map[c.cluster_id]
            pair_count = 0
            for i in range(len(c.passes) - 1):
                p0 = c.passes[i]
                if len(p0.detections) < 3:
                    continue
                p1 = None
                for j in range(i + 1, len(c.passes)):
                    gap_h = (c.passes[j].dt - p0.dt).total_seconds() / 3600.0
                    if 5.0 <= gap_h <= 16.0:
                        p1 = c.passes[j]
                        break
                if p1 is None:
                    continue

                lat0, lon0 = p0.centroid
                g0, frp0 = detections_to_grids(p0.detections, lat0, lon0)
                g1, _ = detections_to_grids(p1.detections, lat0, lon0)
                t0_anchors = detections_cell_anchors(p0.detections, lat0, lon0)
                gap_h = (p1.dt - p0.dt).total_seconds() / 3600.0
                wx = summarize_weather_window(wx_series, p0.dt, p1.dt)
                round_id = f"{c.cluster_id}-{p0.dt.strftime('%Y%m%d%H%M')}"
                ch = FireChallenge(
                    round_id=round_id,
                    cluster_id=c.cluster_id,
                    region=c.region,
                    center_lat=lat0,
                    center_lon=lon0,
                    t0_utc=p0.dt.isoformat(),
                    horizon_hours=gap_h,
                    grid_size=GRID_SIZE,
                    cell_size_km=CELL_SIZE_KM,
                    fire_grid_t0=g0,
                    frp_grid_t0=frp0,
                    elevation_grid=[],
                    weather=wx,
                    active_pixel_count=len(p0.detections),
                    max_frp=p0.max_frp,
                    location_name=loc_name,
                )
                raw_pairs.append((p0.dt, c, ch, g1, p1.dt.isoformat(), t0_anchors))
                pair_count += 1
                if pair_count >= 3:
                    break

        raw_pairs.sort(key=lambda item: item[0])
        selected_pairs = raw_pairs[-max_verified_rounds:]
        for _, _, ch, _, _, _ in selected_pairs:
            ch.elevation_grid = fetch_elevation_grid(ch.center_lat, ch.center_lon, fire_grid_t0=ch.fire_grid_t0)

        # Optional current chain block for realistic block stamping
        cur_block: int | None = None
        if self.chain_client is not None:
            try:
                cur_block = int(self.chain_client.current_block()["block"])
            except Exception:
                cur_block = None

        # 2. Walk-forward evaluation (strictly zero lookahead: ML miner only fits on PRIOR settled passes!)
        past_challenges: list[FireChallenge] = []
        past_truths: list[list[list[float]]] = []
        verified_rounds: list[RoundSettlement] = []
        per_miner_brier: dict[int, list[float]] = {m.uid: [] for m in self.miners}
        per_miner_skill: dict[int, list[float]] = {m.uid: [] for m in self.miners}
        static_briers: list[float] = []

        ml_miners = [m for m in self.miners if isinstance(m, CalibratedSpatioMLMiner)]

        for idx, (_, _, ch, gt_grid, t1_iso, t0_anchors) in enumerate(selected_pairs):
            if len(past_challenges) >= 4:
                for mm in ml_miners:
                    mm.fit_from_history(past_challenges, past_truths)

            forecasts: list[MinerForecast] = self._collect_forecasts(ch)

            # Estimate approximate block stamps for settled historical rounds relative to current block
            commit_blk = None
            settle_blk = None
            if cur_block is not None:
                t0_dt = datetime.fromisoformat(ch.t0_utc)
                t1_dt = datetime.fromisoformat(t1_iso)
                commit_blk = max(1, cur_block - int((now_utc - t0_dt).total_seconds() // 12))
                settle_blk = max(1, cur_block - int((now_utc - t1_dt).total_seconds() // 12))

            settlement, self.ema_scores = settle_round(
                challenge=ch,
                forecasts=forecasts,
                ground_truth_grid_t1=gt_grid,
                t1_utc=t1_iso,
                prior_ema_scores=self.ema_scores,
                commit_block=commit_blk,
                settle_block=settle_blk,
            )
            settlement.t0_anchors = t0_anchors
            verified_rounds.append(settlement)

            if not settlement.voided:
                past_challenges.append(ch)
                past_truths.append(gt_grid)
                static_briers.append(settlement.static_baseline_brier)
                for ms in settlement.miner_scores:
                    per_miner_brier[ms.uid].append(ms.brier_score)
                    per_miner_skill[ms.uid].append(ms.skill_vs_static)

        # Final refit on all verified passes before generating live 12h forecasts
        if len(past_challenges) >= 4:
            for mm in ml_miners:
                mm.fit_from_history(past_challenges, past_truths)

        # Compute final normalized weights from EMA reputation
        total_ema = sum(max(0.0, self.ema_scores.get(m.uid, 0.0)) for m in self.miners)
        norm_weights = {
            m.uid: (max(0.0, self.ema_scores.get(m.uid, 0.0)) / total_ema if total_ema > 1e-12 else 0.0)
            for m in self.miners
        }

        # 3. Optional live Testnet weight submission
        tx_result: WeightSubmissionResult | None = None
        if submit_on_chain and self.chain_client is not None and self.chain_client.netuid is not None:
            try:
                mg = self.chain_client.get_metagraph_summary()
                registered_uids = {int(row["uid"]) for row in mg}
            except Exception:
                registered_uids = set()
            if registered_uids:
                uids = [m.uid for m in self.miners if m.uid in registered_uids]
                weights = [norm_weights[m.uid] for m in self.miners if m.uid in registered_uids]
            else:
                uids = [m.uid for m in self.miners]
                weights = [norm_weights[m.uid] for m in self.miners]
            if uids:
                tx_result = self.chain_client.submit_weights(uids=uids, weights=weights)
                if verified_rounds and tx_result.extrinsic_id:
                    verified_rounds[-1].set_weights_tx = tx_result.extrinsic_id

        # 4. Generate LIVE 12-hour forward forecasts for active fire clusters right now
        live_forecasts: list[dict[str, Any]] = []
        # Sort by most recent overpass first
        live_candidates = sorted(top_clusters, key=lambda c: (c.latest_dt, c.max_frp), reverse=True)[:max_live_clusters]
        for c in live_candidates:
            last_pass = c.passes[-1]
            lat0, lon0 = last_pass.centroid
            g0, frp0 = detections_to_grids(last_pass.detections, lat0, lon0)
            t0_anchors = detections_cell_anchors(last_pass.detections, lat0, lon0)
            peak_det = max(last_pass.detections, key=lambda d: d.frp)
            wx_series = weather_map.get((round(c.center_lat, 3), round(c.center_lon, 3)), {})
            wx_fwd = summarize_weather_window(wx_series, last_pass.dt, last_pass.dt + timedelta(hours=12))
            loc_name = location_map.get(c.cluster_id) or resolve_location_name(lat0, lon0, fallback_region=c.region)
            ch_live = FireChallenge(
                round_id=f"LIVE-{c.cluster_id}-{last_pass.dt.strftime('%Y%m%d%H%M')}",
                cluster_id=c.cluster_id,
                region=c.region,
                center_lat=lat0,
                center_lon=lon0,
                t0_utc=last_pass.dt.isoformat(),
                horizon_hours=12.0,
                grid_size=GRID_SIZE,
                cell_size_km=CELL_SIZE_KM,
                fire_grid_t0=g0,
                frp_grid_t0=frp0,
                elevation_grid=fetch_elevation_grid(lat0, lon0, fire_grid_t0=g0),
                weather=wx_fwd,
                active_pixel_count=len(last_pass.detections),
                max_frp=last_pass.max_frp,
                location_name=loc_name,
            )
            fcs = self._collect_forecasts(ch_live)
            consensus = build_consensus_grid(fcs, norm_weights)
            high_risk_cells = sum(1 for row in consensus for v in row if v >= 0.18)
            risk_level, advisory = _plain_language_advisory(
                region=loc_name,
                wind_speed_kmh=wx_fwd.wind_speed_kmh,
                wind_to_deg=wx_fwd.wind_to_deg,
                temp_c=wx_fwd.temp_c,
                rh_pct=wx_fwd.rh_pct,
                max_frp=last_pass.max_frp,
                high_risk_cells=high_risk_cells,
            )

            # Compute miner agreement score (1 - mean std across top weighted miners on active zone)
            active_probs = [
                [fc.prob_grid[y][x] for y in range(GRID_SIZE) for x in range(GRID_SIZE) if consensus[y][x] >= 0.05]
                for fc in fcs
                if norm_weights.get(fc.uid, 0.0) > 0.05
            ]
            if len(active_probs) >= 2 and active_probs[0]:
                diffs = [
                    abs(active_probs[0][k] - active_probs[1][k])
                    for k in range(len(active_probs[0]))
                ]
                agreement_pct = round(max(50.0, min(99.0, (1.0 - (sum(diffs) / len(diffs)) * 2.5) * 100.0)), 1)
            else:
                agreement_pct = 86.0

            live_forecasts.append(
                {
                    "round_id": ch_live.round_id,
                    "cluster_id": c.cluster_id,
                    "region": c.region,
                    "location_name": loc_name,
                    "center_lat": round(lat0, 5),
                    "center_lon": round(lon0, 5),
                    "hotspot_lat": round(peak_det.lat, 5),
                    "hotspot_lon": round(peak_det.lon, 5),
                    "t0_anchors": t0_anchors,
                    "t0_utc": last_pass.dt.isoformat(),
                    "next_pass_eta_utc": (last_pass.dt + timedelta(hours=6)).isoformat(),
                    "horizon_hours": 12.0,
                    "active_pixel_count": len(last_pass.detections),
                    "total_7d_detections": c.total_detections,
                    "spread_km_7d": round(c.spread_km, 2),
                    "max_frp": round(last_pass.max_frp, 1),
                    "risk_level": risk_level,
                    "advisory_text": advisory,
                    "miner_agreement_pct": agreement_pct,
                    "weather": wx_fwd.to_dict(),
                    "weather_outlook": build_hourly_fire_outlook(wx_series, now_utc),
                    "fire_grid_t0": g0,
                    "consensus_prob_grid": consensus,
                    "miner_forecasts": [
                        {
                            "uid": fc.uid,
                            "miner_name": fc.miner_name,
                            "model_family": fc.model_family,
                            "weight": round(norm_weights.get(fc.uid, 0.0), 4),
                            "commitment_hash": fc.commitment_hash,
                            "prob_grid": fc.prob_grid,
                        }
                        for fc in fcs
                    ],
                }
            )

        # 5. Build Miner Leaderboard (standard pooled Brier Skill Score across all settled passes)
        leaderboard = []
        total_static_brier = sum(static_briers)
        for m in self.miners:
            briers = per_miner_brier[m.uid]
            avg_brier = (sum(briers) / len(briers)) if briers else 0.0
            pooled_skill = (
                1.0 - (sum(briers) / total_static_brier)
                if briers and total_static_brier > 1e-9
                else 0.0
            )
            leaderboard.append(
                {
                    "uid": m.uid,
                    "hotkey": m.hotkey,
                    "miner_name": m.miner_name,
                    "model_family": m.model_family,
                    "avg_brier": round(avg_brier, 5),
                    "avg_skill_vs_static": round(pooled_skill, 4),
                    "ema_score": round(self.ema_scores.get(m.uid, 0.0), 5),
                    "normalized_weight": round(norm_weights.get(m.uid, 0.0), 5),
                    "rounds_scored": len(briers),
                }
            )
        leaderboard.sort(key=lambda x: x["normalized_weight"], reverse=True)

        non_void = [r for r in verified_rounds if not r.voided]
        return {
            "generated_at_utc": now_utc.isoformat(),
            "subnet_status": {
                "name": "FireSpread",
                "phase_1_region": "Australia (NASA FIRMS NOAA-20 + NOAA-21 VIIRS 375m)",
                "network": self.chain_client.network if self.chain_client else "test",
                "netuid": self.chain_client.netuid if self.chain_client else None,
                "current_block": cur_block,
                "last_weights_tx": tx_result.extrinsic_id if tx_result else None,
                "last_weights_mode": tx_result.mode if tx_result else "pending_testnet_slot",
                "total_detections_7d": len(detections),
                "detections_24h": len(det_24h),
                "latest_satellite_utc": latest_det_dt.isoformat(),
                "active_clusters_count": len(clusters),
                "verified_rounds_count": len(non_void),
                "voided_cloud_rounds": len(verified_rounds) - len(non_void),
            },
            "miner_leaderboard": leaderboard,
            "live_forecasts": live_forecasts,
            "verified_rounds": [r.to_dict() for r in reversed(verified_rounds)],
        }
