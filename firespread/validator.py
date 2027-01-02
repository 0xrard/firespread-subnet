"""FireSpread Validator Orchestrator — Live NASA FIRMS Ingestion, Pre-Outcome Receipt-Store,
Dynamic Metagraph Miner Discovery, Settlement & On-Chain Weight Submission.

Post-audit hardened (B-01, B-02, A1-A5, B-09, B-12, B-13):
- B-01: Live challenges get nonce-bearing round_ids & strict pre-outcome receipt deadlines;
  receipts are stored in ValidatorReceiptStore before T1 and settled idempotently once T1 arrives.
  Any forecast/oracle arriving after `t0 + horizon - margin` or after T1 is strictly rejected.
- B-02: Supports dynamic metagraph miners (any UID >= 1, including external UID >= 5).
  NO silent identity fallback: if a UID has a remote endpoint and fails/returns invalid sig/grid,
  it is recorded as missing (scores 0.0) — NEVER replaced with an in-process local model!
- B-09/B-12: T1 +/- 1h cloud voiding (with explicit unknown status) and burnable land mask enforced.
- B-13: Persistent EMA, newcomer ramp, pooled scoring stats, and real non-fabricated agreement %.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from firespread.chain import BittensorChainClient, WeightSubmissionResult, validate_axon_endpoint
from firespread.weight_submit import (
    DEFAULT_ACTIVITY_CUTOFF_BLOCKS,
    DEFAULT_KEEPALIVE_BLOCKS,
    DEFAULT_WEIGHTS_RATE_LIMIT_BLOCKS,
    EXPECTED_TESTNET_VALIDATOR_UID,
    public_weight_map,
    resolve_expected_validator_hotkey,
    should_submit_weights,
    weights_changed,
)
from firespread.config import CELL_SIZE_KM, CLOUD_VOID_THRESHOLD_PCT, GRID_SIZE
from firespread.data.firms import (
    FireCluster,
    FireDetection,
    extract_fire_clusters,
    fetch_firms_detections,
    filter_detections_in_window,
    km_offsets,
)
from firespread.data.geocode import resolve_location_name
from firespread.data.grid import detections_cell_anchors, detections_to_grids
from firespread.data.weather import (
    build_hourly_fire_outlook,
    fetch_elevation_grid,
    fetch_fuel_grid,
    fetch_weather_batch,
    summarize_cloud_at_t1,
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
from firespread.protocol import (
    FireChallenge,
    MinerForecast,
    RoundSettlement,
    format_utc_z,
    generate_round_id,
)
from firespread.receipt_store import ValidatorReceiptStore
from firespread.scoring import (
    build_consensus_grid,
    compute_miner_agreement,
    fit_climatology_rates,
    settle_round,
)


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
        miners: list[BaseFireMiner] | None = None,
        chain_client: BittensorChainClient | None = None,
        remote_endpoints: dict[int, str] | None = None,
        remote_hotkeys: dict[int, str] | None = None,
        network_client: FireSpreadNetworkClient | None = None,
        receipt_store: ValidatorReceiptStore | None = None,
        state_path: Path | str | None = None,
        discover_metagraph_miners: bool = False,
        allow_private_endpoints: bool = False,
    ) -> None:
        self.miners: list[BaseFireMiner] = list(miners or [])
        self.chain_client = chain_client
        self.remote_endpoints: dict[int, str] = dict(remote_endpoints or {})
        self.remote_hotkeys: dict[int, str] = {m.uid: m.hotkey for m in self.miners}
        if remote_hotkeys:
            self.remote_hotkeys.update({int(k): str(v) for k, v in remote_hotkeys.items()})
        self.miner_meta: dict[int, tuple[str, str]] = {
            m.uid: (m.miner_name, m.model_family) for m in self.miners
        }
        self.allow_private_endpoints = allow_private_endpoints
        self.network_client = network_client or FireSpreadNetworkClient(
            allow_private_endpoints=allow_private_endpoints
        )
        self.receipt_store = receipt_store or ValidatorReceiptStore(state_path=state_path)
        self.ema_scores: dict[int, float] = dict(self.receipt_store.ema_scores)
        self.miner_round_counts: dict[int, int] = dict(self.receipt_store.miner_round_counts)
        self.pooled_stats: dict[int, dict[str, float]] = {
            int(k): dict(v) for k, v in self.receipt_store.pooled_stats.items()
        }
        self.uid_hotkeys: dict[int, str] = dict(self.receipt_store.uid_hotkeys)
        self.remote_hits: int = 0
        self.remote_misses: int = 0
        self.remote_targets_queried: int = 0
        self.discovery_error: str | None = None
        self.last_weights_error: str | None = None
        self.last_weight_submission: dict[str, Any] = dict(self.receipt_store.weight_submission)
        self.discover_metagraph_miners = discover_metagraph_miners
        for miner in self.miners:
            self._bind_uid_hotkey(int(miner.uid), str(miner.hotkey))
        if self.discover_metagraph_miners and self.chain_client is not None:
            try:
                self.refresh_metagraph_miners()
            except Exception as exc:
                # Transient chain RPC outages must not crash validator startup.
                self.discovery_error = f"{type(exc).__name__}: {exc}"

    def refresh_metagraph_miners(self) -> dict[int, str]:
        """Dynamically discover ALL registered miner UIDs (>= 1) advertising valid public Axons (B-02).

        Always excludes validator UID 0 and this validator's own hotkey so a validator never queries itself.
        """
        if self.chain_client is None:
            return {}
        own_hotkey = (
            self.network_client.validator_keypair.ss58_address
            if self.network_client.validator_keypair is not None
            else ""
        )
        discovered: dict[int, str] = {}
        for row in self.chain_client.get_metagraph_summary():
            uid = int(row["uid"])
            hotkey = str(row.get("hotkey", "")).strip()
            if uid == 0 or (own_hotkey and hotkey == own_hotkey):
                continue
            url = validate_axon_endpoint(
                ip=str(row.get("axon_ip", "")),
                port=int(row.get("axon_port", 0) or 0),
                allow_private=self.allow_private_endpoints,
            )
            if url is not None and hotkey:
                self.remote_endpoints[uid] = url
                self._bind_uid_hotkey(uid, hotkey)
                self.miner_meta.setdefault(uid, (f"Miner-{uid}", "External Bittensor Miner"))
                discovered[uid] = url
        return discovered

    def _bind_uid_hotkey(self, uid: int, hotkey: str) -> None:
        """Keep reputation bound to the hotkey currently occupying `uid`."""
        reset = self.receipt_store.bind_uid_hotkey(uid, hotkey)
        hk = str(hotkey or "").strip()
        if hk:
            self.remote_hotkeys[int(uid)] = hk
            self.uid_hotkeys[int(uid)] = hk
        if reset:
            self.ema_scores.pop(int(uid), None)
            self.miner_round_counts.pop(int(uid), None)
            self.pooled_stats.pop(int(uid), None)

    def all_known_uids(self) -> list[int]:
        uids = {int(m.uid) for m in self.miners} | {int(u) for u in self.remote_endpoints.keys()} | {
            int(u) for u in self.ema_scores.keys()
        }
        return sorted(u for u in uids if u != 0)

    def _expected_miner_meta(self) -> dict[int, tuple[str, str, str]]:
        out: dict[int, tuple[str, str, str]] = {}
        for u in self.all_known_uids():
            name, fam = self.miner_meta.get(u, (f"Miner-{u}", "Registered Miner"))
            hk = self.remote_hotkeys.get(u, "")
            out[u] = (hk, name, fam)
        return out

    def _collect_forecasts(
        self,
        challenge: FireChallenge,
        allow_remote: bool = True,
        allow_local: bool = True,
    ) -> list[MinerForecast]:
        """Query dynamic remote HTTP miners + local reference miners WITHOUT silent identity fallback (B-02).

        - Every UID in `self.remote_endpoints` (including external UIDs >= 5 not in `self.miners`)
          is queried strictly over HTTP with sr25519 verification.
        - If a remote UID fails (offline, timeout, 401, invalid signature, invalid grid), it is
          counted in `remote_misses` and NEVER silently replaced by an in-process local model!
        - Local in-process miners are invoked ONLY for UIDs without a remote endpoint.
        """
        forecasts: list[MinerForecast] = []
        remote_targets: list[tuple[int, str, str]] = []
        if allow_remote:
            for uid in sorted(self.remote_endpoints.keys()):
                hotkey = self.remote_hotkeys.get(uid, "")
                if not hotkey:
                    continue
                remote_targets.append((uid, hotkey, self.remote_endpoints[uid]))

        remote_results = self.network_client.query_miners(remote_targets, challenge) if remote_targets else {}
        self.remote_targets_queried += len(remote_targets)
        self.remote_hits += len(remote_results)
        self.remote_misses += max(0, len(remote_targets) - len(remote_results))

        for uid in sorted(remote_results.keys()):
            fc = remote_results[uid]
            fc.source = "remote"
            self.miner_meta[uid] = (fc.miner_name, fc.model_family)
            forecasts.append(fc)

        if allow_local:
            local_by_uid = {m.uid: m for m in self.miners}
            for uid, m in sorted(local_by_uid.items()):
                if uid in self.remote_endpoints:
                    # B-02: NEVER fall back to local model when this UID has a remote endpoint!
                    continue
                fc = m.forecast(challenge)
                fc.source = "local"
                fc.challenge_hash = challenge.compute_challenge_hash()
                fc.received_at_utc = datetime.now(timezone.utc).isoformat()
                forecasts.append(fc)

        return forecasts

    def _sync_state_to_store(self) -> None:
        self.receipt_store.ema_scores = dict(self.ema_scores)
        self.receipt_store.miner_round_counts = dict(self.miner_round_counts)
        self.receipt_store.pooled_stats = {int(k): dict(v) for k, v in self.pooled_stats.items()}
        self.receipt_store.uid_hotkeys = dict(self.uid_hotkeys)
        self.receipt_store.weight_submission = dict(self.last_weight_submission)
        self.receipt_store.save()

    def settle_pending_receipts(
        self,
        clusters: list[FireCluster],
        weather_map: dict[tuple[float, float], dict[datetime, dict[str, float]]],
        cur_block: int | None = None,
        distance_rates: tuple[tuple[float, float], ...] | None = None,
        all_detections: list[FireDetection] | None = None,
        historical_pairs: list[
            tuple[datetime, list[list[float]], list[list[float]], list[list[float]] | None]
        ]
        | None = None,
    ) -> list[RoundSettlement]:
        """Settle pre-committed live challenges once a matching T1 NASA VIIRS/MODIS overpass arrives (B-01)."""
        clusters_by_id = {c.cluster_id: c for c in clusters}
        settled_out: list[RoundSettlement] = []
        expected_uids = self.all_known_uids()

        # Walk-forward pool of completed non-void (t1_dt, g0, g1, elev) pairs strictly filtered by t1_dt <= t0_dt
        avail_hist: list[
            tuple[datetime, list[list[float]], list[list[float]], list[list[float]] | None]
        ] = list(historical_pairs or [])

        # Settle pending rounds in chronological T0 order so earlier completed passes inform later rounds walk-forward
        pending_items = self.receipt_store.get_pending_challenges_with_receipts()

        def _parse_utc(iso_str: str) -> datetime:
            dt = datetime.fromisoformat(iso_str)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)

        pending_items.sort(key=lambda item: _parse_utc(item[0].t0_utc))
        marked_any = False

        for ch, receipts, entry in pending_items:
            c = clusters_by_id.get(ch.cluster_id)
            if c is None and clusters:
                # Proximity fallback so legacy pending rounds never orphan if split boxes merged
                best_c = None
                best_km = 14.0
                for cand in clusters:
                    d_km = math.hypot(*km_offsets(cand.center_lat, cand.center_lon, ch.center_lat, ch.center_lon))
                    if d_km <= best_km:
                        best_km = d_km
                        best_c = cand
                c = best_c
            if c is None:
                continue
            t0_dt = _parse_utc(ch.t0_utc)

            # Find first satellite overpass 5h..16h strictly AFTER t0
            t1_pass = None
            for p in c.passes:
                gap_h = (p.dt - t0_dt).total_seconds() / 3600.0
                if 5.0 <= gap_h <= 16.0:
                    t1_pass = p
                    break
            if t1_pass is None:
                continue

            # Strictly verify every receipt signature + deadline + T1 ordering before settlement (B-01)!
            valid_fcs = self.receipt_store.receipts_to_forecasts(receipts, t1_pass.dt, challenge=ch)
            if not valid_fcs:
                self.receipt_store.mark_settled(
                    ch.round_id,
                    [],
                    {"voided": True, "reason": "no_pre_outcome_receipts"},
                    persist=False,
                )
                marked_any = True
                continue

            t1_dets = (
                filter_detections_in_window(all_detections, ch.center_lat, ch.center_lon, t1_pass.dt)
                if all_detections
                else []
            ) or t1_pass.detections
            g1, _ = detections_to_grids(t1_dets, ch.center_lat, ch.center_lon)
            wx_series = (
                weather_map.get((round(c.center_lat, 3), round(c.center_lon, 3)))
                or weather_map.get((round(ch.center_lat, 3), round(ch.center_lon, 3)))
                or {}
            )
            t1_cloud, cloud_status = summarize_cloud_at_t1(wx_series, t1_pass.dt)

            # Zero-lookahead walk-forward 4-bin climatology rates (strictly prior pairs with T1 <= current T0)
            round_rates = distance_rates
            if round_rates is None and avail_hist:
                elig_t0 = [g0_h for pt1, g0_h, _, _ in avail_hist if pt1 <= t0_dt]
                elig_gt = [g1_h for pt1, _, g1_h, _ in avail_hist if pt1 <= t0_dt]
                elig_el = [el_h for pt1, _, _, el_h in avail_hist if pt1 <= t0_dt]
                if len(elig_t0) >= 3:
                    round_rates = fit_climatology_rates(elig_t0, elig_gt, elig_el)

            settlement, self.ema_scores = settle_round(
                challenge=ch,
                forecasts=valid_fcs,
                ground_truth_grid_t1=g1,
                t1_utc=format_utc_z(t1_pass.dt),
                prior_ema_scores=self.ema_scores,
                cloud_cover_pct=t1_cloud,
                cloud_data_status=cloud_status,
                commit_block=entry.get("commit_block"),
                settle_block=cur_block,
                distance_rates=round_rates,
                pooled_stats=self.pooled_stats,
                miner_round_counts=self.miner_round_counts,
                expected_uids=expected_uids,
                expected_miner_meta=self._expected_miner_meta(),
                commit_block_estimated=False,
                settlement_mode="pre_committed",
                reward_enabled=True,
            )
            settlement.t0_anchors = entry.get("t0_anchors", {})
            # Persist settlement flags and updated scores in one atomic save below.
            self.receipt_store.mark_settled(
                ch.round_id,
                [fc.uid for fc in valid_fcs],
                {"t1_utc": format_utc_z(t1_pass.dt), "voided": settlement.voided},
                persist=False,
            )
            marked_any = True
            if not settlement.voided:
                t1_dt_utc = t1_pass.dt if t1_pass.dt.tzinfo is not None else t1_pass.dt.replace(tzinfo=timezone.utc)
                if not any(
                    pt1 == t1_dt_utc and g0_h == ch.fire_grid_t0 and g1_h == g1
                    for pt1, g0_h, g1_h, _ in avail_hist
                ):
                    avail_hist.append((t1_dt_utc, ch.fire_grid_t0, g1, ch.elevation_grid or None))
            settled_out.append(settlement)

        if marked_any or settled_out:
            self._sync_state_to_store()
        return settled_out

    def _chain_call(self, name: str, default: Any = None, **kwargs: Any) -> Any:
        if self.chain_client is None or not hasattr(self.chain_client, name):
            return default
        try:
            return getattr(self.chain_client, name)(**kwargs)
        except Exception:
            return default

    def _submit_cycle_weights(
        self,
        all_uids: list[int],
        norm_weights: dict[int, float],
        cur_block: int | None,
    ) -> tuple[WeightSubmissionResult | None, dict[str, Any]]:
        """Build the on-chain vector, apply the owner-UID fallback, and submit when due."""
        meta = dict(self.last_weight_submission)
        meta["last_skip_reason"] = None
        meta["last_attempt_fallback"] = False
        registered_hotkeys: dict[int, str] = {}
        try:
            mg = self.chain_client.get_metagraph_summary() if self.chain_client is not None else []
            registered_hotkeys = {
                int(row["uid"]): str(row.get("hotkey", "")).strip()
                for row in mg
            }
        except Exception:
            registered_hotkeys = {}

        miner_uids: list[int] = []
        miner_weights: list[float] = []
        if registered_hotkeys:
            for u in all_uids:
                chain_hk = registered_hotkeys.get(u)
                if chain_hk is None:
                    continue
                local_hk = str(self.remote_hotkeys.get(u) or self.uid_hotkeys.get(u) or "").strip()
                if local_hk and chain_hk and local_hk != chain_hk:
                    continue
                miner_uids.append(u)
                miner_weights.append(float(norm_weights.get(u, 0.0)))
        else:
            miner_uids = list(all_uids)
            miner_weights = [float(norm_weights.get(u, 0.0)) for u in miner_uids]

        fallback = False
        fallback_reason = None
        submit_uids = list(miner_uids)
        submit_weights = list(miner_weights)
        if (not submit_uids) or sum(max(0.0, w) for w in submit_weights) <= 1e-12:
            fallback = True
            owner = self._chain_call("get_owner_fallback_target", default=None)
            if not isinstance(owner, dict) or owner.get("uid") is None:
                # UID 0 is the FireSpread owner/validator on testnet 781; use it only if registered.
                if 0 in registered_hotkeys or not registered_hotkeys:
                    owner = {
                        "uid": 0,
                        "hotkey": registered_hotkeys.get(0, ""),
                        "recycle_or_burn": "Burn",
                        "min_allowed_weights": 1,
                    }
                else:
                    self.last_weights_error = "All miner weights are zero and the subnet owner UID could not be resolved"
                    fail = WeightSubmissionResult(
                        success=False,
                        mode="error",
                        netuid=int(self.chain_client.netuid) if self.chain_client and self.chain_client.netuid is not None else -1,
                        block=cur_block,
                        extrinsic_id=None,
                        message=self.last_weights_error,
                        uids=[],
                        weights=[],
                    )
                    meta.update(
                        {
                            "last_attempt_utc": datetime.now(timezone.utc).isoformat(),
                            "last_success": False,
                            "last_error": self.last_weights_error,
                            "last_attempt_fallback": True,
                        }
                    )
                    return fail, meta
            owner_uid = int(owner["uid"])
            recycle_or_burn = str(owner.get("recycle_or_burn") or "Burn")
            fallback_reason = (
                f"All miner weights were zero; submitted 100% weight to subnet owner UID {owner_uid} "
                f"so miner emission is withheld and {recycle_or_burn.lower()}ed"
            )
            submit_uids = [owner_uid]
            submit_weights = [1.0]
            min_allowed = int(owner.get("min_allowed_weights") or 1)
            if min_allowed > 1 and owner_uid != EXPECTED_TESTNET_VALIDATOR_UID:
                self.last_weights_error = (
                    f"Owner UID fallback is invalid because min_allowed_weights={min_allowed} "
                    "and the owner UID is not the submitting validator"
                )
                fail = WeightSubmissionResult(
                    success=False,
                    mode="error",
                    netuid=int(self.chain_client.netuid) if self.chain_client and self.chain_client.netuid is not None else -1,
                    block=cur_block,
                    extrinsic_id=None,
                    message=self.last_weights_error,
                    uids=submit_uids,
                    weights=submit_weights,
                )
                meta.update(
                    {
                        "last_attempt_utc": datetime.now(timezone.utc).isoformat(),
                        "last_success": False,
                        "last_error": self.last_weights_error,
                        "last_attempt_fallback": True,
                        "last_fallback_reason": fallback_reason,
                    }
                )
                return fail, meta

        timing = self._chain_call("get_weight_timing", default={}, uid=EXPECTED_TESTNET_VALIDATOR_UID) or {}
        prev_uids = meta.get("last_success_uids") if isinstance(meta.get("last_success_uids"), list) else None
        prev_weights = meta.get("last_success_weights_list") if isinstance(meta.get("last_success_weights_list"), list) else None
        changed = weights_changed(prev_uids, prev_weights, submit_uids, submit_weights)
        should_submit, reason = should_submit_weights(
            weights_changed_since_last=changed,
            last_success=meta.get("last_success") if "last_success" in meta else None,
            blocks_since_last_update=timing.get("blocks_since_last_update"),
            rate_limit_blocks=int(timing.get("weights_rate_limit") or DEFAULT_WEIGHTS_RATE_LIMIT_BLOCKS),
            keepalive_blocks=DEFAULT_KEEPALIVE_BLOCKS,
            activity_cutoff_blocks=int(timing.get("activity_cutoff") or DEFAULT_ACTIVITY_CUTOFF_BLOCKS),
        )
        meta["last_attempt_fallback"] = fallback
        meta["last_fallback_reason"] = fallback_reason
        meta["last_decision_reason"] = reason
        if not should_submit:
            meta["last_skip_reason"] = reason
            return None, meta

        if self.chain_client is not None and hasattr(self.chain_client, "verify_validator_hotkey"):
            expected = resolve_expected_validator_hotkey()
            try:
                self.chain_client.verify_validator_hotkey(
                    expected_ss58=expected,
                    uid=EXPECTED_TESTNET_VALIDATOR_UID,
                )
            except Exception as exc:
                self.last_weights_error = f"{type(exc).__name__}: {exc}"
                fail = WeightSubmissionResult(
                    success=False,
                    mode="error",
                    netuid=int(self.chain_client.netuid),
                    block=cur_block,
                    extrinsic_id=None,
                    message=self.last_weights_error,
                    uids=submit_uids,
                    weights=submit_weights,
                )
                meta.update(
                    {
                        "last_attempt_utc": datetime.now(timezone.utc).isoformat(),
                        "last_success": False,
                        "last_error": self.last_weights_error,
                    }
                )
                return fail, meta

        try:
            tx_result = self.chain_client.submit_weights(uids=submit_uids, weights=submit_weights)
        except Exception as exc:
            self.last_weights_error = f"{type(exc).__name__}: {exc}"
            tx_result = WeightSubmissionResult(
                success=False,
                mode="error",
                netuid=int(self.chain_client.netuid),
                block=cur_block,
                extrinsic_id=None,
                message=self.last_weights_error,
                uids=submit_uids,
                weights=submit_weights,
            )
        if tx_result is not None and not tx_result.success:
            self.last_weights_error = self.last_weights_error or tx_result.message
        meta.update(
            {
                "last_attempt_utc": datetime.now(timezone.utc).isoformat(),
                "last_attempt_block": tx_result.block if tx_result is not None else cur_block,
                "last_attempt_mode": tx_result.mode if tx_result is not None else None,
                "last_success": bool(tx_result.success) if tx_result is not None else False,
                "last_error": None if tx_result is not None and tx_result.success else (self.last_weights_error or (tx_result.message if tx_result else None)),
                "last_submitted_uids": list(submit_uids),
                "last_submitted_weights_list": [float(w) for w in submit_weights],
                "last_submitted_weights": public_weight_map(submit_uids, submit_weights),
                "last_attempt_fallback": fallback,
                "last_fallback_reason": fallback_reason,
            }
        )
        if tx_result is not None and tx_result.success:
            meta.update(
                {
                    "last_success_tx": tx_result.extrinsic_id,
                    "last_success_mode": tx_result.mode,
                    "last_success_block": tx_result.block,
                    "last_success_uids": list(submit_uids),
                    "last_success_weights_list": [float(w) for w in submit_weights],
                    "last_success_weights": public_weight_map(submit_uids, submit_weights),
                    "last_success_fallback": fallback,
                    "last_success": True,
                    "last_error": None,
                }
            )
            self.last_weights_error = None
        return tx_result, meta

    def run_live_cycle(
        self,
        max_clusters: int = 12,
        max_verified_rounds: int = 18,
        max_live_clusters: int = 8,
        submit_on_chain: bool = False,
        allow_historical_bootstrap: bool = True,
    ) -> dict[str, Any]:
        """Fetch live NASA FIRMS Australia data, settle pre-committed rounds, commit live forecasts, and emit weights."""
        if self.discover_metagraph_miners and self.chain_client is not None:
            try:
                self.refresh_metagraph_miners()
                self.discovery_error = None
            except Exception as exc:
                self.discovery_error = f"{type(exc).__name__}: {exc}"

        detections = fetch_firms_detections(window="7d")
        now_utc = datetime.now(timezone.utc)
        latest_det_dt = detections[-1].dt if detections else now_utc
        det_24h = [d for d in detections if (latest_det_dt - d.dt) <= timedelta(hours=24)]

        clusters = extract_fire_clusters(detections)
        top_clusters = clusters[:max_clusters]
        clusters_by_id = {c.cluster_id: c for c in clusters}

        # Prune expired pending challenges first, then include coordinates of ALL active pending rounds
        # so clusters that move outside top_clusters[:max_clusters] before T1 still receive real T1 cloud
        # observations instead of being falsely voided as status=unknown.
        self.receipt_store.prune_expired_pending(now_utc)
        coords: list[tuple[float, float]] = []
        seen_coords: set[tuple[float, float]] = set()
        for c in top_clusters:
            key = (round(c.center_lat, 3), round(c.center_lon, 3))
            if key not in seen_coords:
                seen_coords.add(key)
                coords.append((c.center_lat, c.center_lon))
        for ch_p, _, _ in self.receipt_store.get_pending_challenges_with_receipts():
            c_p = clusters_by_id.get(ch_p.cluster_id)
            lat_p = c_p.center_lat if c_p is not None else ch_p.center_lat
            lon_p = c_p.center_lon if c_p is not None else ch_p.center_lon
            key = (round(lat_p, 3), round(lon_p, 3))
            if key not in seen_coords:
                seen_coords.add(key)
                coords.append((lat_p, lon_p))
        weather_map = fetch_weather_batch(coords, past_days=8, forecast_days=2)

        location_map: dict[str, str] = {}
        for c in top_clusters:
            location_map[c.cluster_id] = resolve_location_name(c.center_lat, c.center_lon, fallback_region=c.region)

        cur_block: int | None = None
        if self.chain_client is not None:
            try:
                cur_block = int(self.chain_client.current_block()["block"])
            except Exception:
                cur_block = None

        netuid_val = self.chain_client.netuid if (self.chain_client and self.chain_client.netuid is not None) else 781
        val_hk = (
            self.network_client.validator_keypair.ss58_address
            if self.network_client.validator_keypair is not None
            else ""
        )

        # 1. Reconstruct 7-day completed satellite transitions FIRST (read-only) so both live pending
        #    settlement (1A) and ML/bootstrap rehydration (1B) share the exact same walk-forward 4-bin
        #    climatology calibration (strictly filtered T1 <= T0, zero lookahead).
        live_rounds_before = max(self.miner_round_counts.values(), default=0)
        may_emit_bootstrap = bool(allow_historical_bootstrap and live_rounds_before < 4)

        raw_pairs: list[
            tuple[datetime, FireCluster, FireChallenge, list[list[float]], str, dict[str, list[float]], float, str]
        ] = []
        for c in top_clusters:
            wx_series = weather_map.get((round(c.center_lat, 3), round(c.center_lon, 3)), {})
            loc_name = location_map[c.cluster_id]
            cluster_pairs: list[
                tuple[datetime, FireCluster, FireChallenge, list[list[float]], str, dict[str, list[float]], float, str]
            ] = []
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

                hist_key = f"HIST-{c.cluster_id}-{p0.dt.strftime('%Y%m%d%H%M')}"
                t0_iso = format_utc_z(p0.dt)
                already_pre = self.receipt_store.is_settled(hist_key) or self.receipt_store.has_cluster_t0_round(
                    c.cluster_id, t0_iso
                )
                t1_cloud, cloud_status = summarize_cloud_at_t1(wx_series, p1.dt)
                # Skip cloud-occluded pairs when we won't emit a bootstrap void record
                if (not may_emit_bootstrap or already_pre) and (
                    cloud_status == "unknown" or t1_cloud > CLOUD_VOID_THRESHOLD_PCT
                ):
                    continue

                lat0, lon0 = p0.centroid
                g0, frp0 = detections_to_grids(p0.detections, lat0, lon0)
                p1_dets = filter_detections_in_window(detections, lat0, lon0, p1.dt) or p1.detections
                g1, _ = detections_to_grids(p1_dets, lat0, lon0)
                t0_anchors = detections_cell_anchors(p0.detections, lat0, lon0)
                gap_h = (p1.dt - p0.dt).total_seconds() / 3600.0
                wx = summarize_weather_window(wx_series, p0.dt, p1.dt)
                ch = FireChallenge(
                    round_id=hist_key,
                    cluster_id=c.cluster_id,
                    region=c.region,
                    center_lat=lat0,
                    center_lon=lon0,
                    t0_utc=t0_iso,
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
                    netuid=netuid_val,
                    validator_hotkey=val_hk,
                )
                cluster_pairs.append(
                    (p0.dt, c, ch, g1, format_utc_z(p1.dt), t0_anchors, t1_cloud, cloud_status)
                )
            # Keep the 4 most recent day+night pairs per cluster so ML sees recent diurnal balance
            raw_pairs.extend(cluster_pairs[-4:])

        raw_pairs.sort(key=lambda item: item[0])
        history_cap = max(max_verified_rounds, 24)
        selected_pairs = raw_pairs[-history_cap:]
        climatology_history: list[
            tuple[datetime, list[list[float]], list[list[float]], list[list[float]] | None]
        ] = []
        for _, _, ch, g1, t1_iso, _, t1_cloud, cloud_status in selected_pairs:
            ch.elevation_grid = fetch_elevation_grid(ch.center_lat, ch.center_lon, fire_grid_t0=ch.fire_grid_t0)
            ch.fuel_grid = fetch_fuel_grid(ch.center_lat, ch.center_lon)
            if cloud_status != "unknown" and t1_cloud <= CLOUD_VOID_THRESHOLD_PCT:
                has_change = any(
                    ch.fire_grid_t0[y][x] != g1[y][x]
                    for y in range(GRID_SIZE)
                    for x in range(GRID_SIZE)
                )
                if has_change:
                    t1_dt_h = datetime.fromisoformat(t1_iso)
                    if t1_dt_h.tzinfo is None:
                        t1_dt_h = t1_dt_h.replace(tzinfo=timezone.utc)
                    climatology_history.append((t1_dt_h, ch.fire_grid_t0, g1, ch.elevation_grid or None))

        # 1A. Settle any pending LIVE rounds whose pre-outcome receipts were stored before T1 (B-01!)
        #     using strict zero-lookahead walk-forward 4-bin climatology rates (`T1 <= current T0`).
        verified_rounds: list[RoundSettlement] = self.settle_pending_receipts(
            clusters=clusters,
            weather_map=weather_map,
            cur_block=cur_block,
            all_detections=detections,
            historical_pairs=climatology_history,
        )

        per_miner_brier: dict[int, list[float]] = {u: [] for u in self.all_known_uids()}
        per_miner_skill: dict[int, list[float]] = {u: [] for u in self.all_known_uids()}
        bootstrap_skill: dict[int, list[float]] = {u: [] for u in self.all_known_uids()}
        static_briers: list[float] = []
        past_challenges: list[tuple[datetime, FireChallenge]] = []
        past_truths: list[list[list[float]]] = []
        past_t0s: list[list[list[float]]] = []
        past_elevs: list[list[list[float]] | None] = []

        for sr in verified_rounds:
            if not sr.voided:
                static_briers.append(sr.static_baseline_brier)
                for ms in sr.miner_scores:
                    if ms.source == "missing":
                        continue
                    per_miner_brier.setdefault(ms.uid, []).append(ms.brier_score)
                    per_miner_skill.setdefault(ms.uid, []).append(ms.skill_vs_static)

        # 1B. Walk-forward 7-day history rehydration (zero-lookahead) + cold-start bootstrap.
        # - Always rehydrates completed non-occluded (p0 -> p1) pairs into `past_challenges` so EmberML
        #   and empirical climatology retain a balanced day+night 7d window across stateless cron runs
        #   (strictly filtered by T1 <= T0 and T1 <= now_utc before every fit — zero lookahead).
        # - Emits diagnostic `historical_bootstrap` settlements (reward_enabled=False, weight=0.0) ONLY
        #   during cold-start (< 4 live pre_committed rounds) and NEVER duplicates any LIVE-* or HIST-*
        #   event for the same (cluster_id, t0_utc). NEVER queries remote HTTP endpoints (B-01 #1).
        ml_miners = [m for m in self.miners if isinstance(m, CalibratedSpatioMLMiner)]
        live_rounds_completed = max(self.miner_round_counts.values(), default=0)
        emit_bootstrap = bool(allow_historical_bootstrap and live_rounds_completed < 4)

        expected_uids = self.all_known_uids()
        expected_meta = self._expected_miner_meta()
        emitted_boot = 0
        for _, c, ch, gt_grid, t1_iso, t0_anchors, t1_cloud, cloud_status in selected_pairs:
            t1_dt = datetime.fromisoformat(t1_iso)
            if t1_dt.tzinfo is None:
                t1_dt = t1_dt.replace(tzinfo=timezone.utc)
            already_recorded = self.receipt_store.is_settled(ch.round_id) or self.receipt_store.has_cluster_t0_round(
                c.cluster_id, ch.t0_utc
            )
            # Single shared eligibility rule for ML/climatology history (both bootstrap and rehydrate paths):
            # non-occluded, known cloud status, and a real thermal delta (no static anomalies).
            hist_eligible = (
                cloud_status != "unknown"
                and t1_cloud <= CLOUD_VOID_THRESHOLD_PCT
                and any(
                    ch.fire_grid_t0[y][x] != gt_grid[y][x]
                    for y in range(GRID_SIZE)
                    for x in range(GRID_SIZE)
                )
            )

            if emit_bootstrap and not already_recorded and emitted_boot < max_verified_rounds:
                # Strict zero-lookahead: only include prior pairs whose T1 <= current T0
                ch_t0_dt = datetime.fromisoformat(ch.t0_utc)
                if ch_t0_dt.tzinfo is None:
                    ch_t0_dt = ch_t0_dt.replace(tzinfo=timezone.utc)
                eligible_ch = []
                eligible_gt = []
                eligible_t0s = []
                eligible_elevs = []
                for (pt1_dt, pch), pgt, pt0g, pel in zip(past_challenges, past_truths, past_t0s, past_elevs):
                    if pt1_dt <= ch_t0_dt:
                        eligible_ch.append(pch)
                        eligible_gt.append(pgt)
                        eligible_t0s.append(pt0g)
                        eligible_elevs.append(pel)
                for mm in ml_miners:
                    if len(eligible_ch) >= 4:
                        mm.fit_from_history(eligible_ch, eligible_gt)
                    else:
                        mm.reset()

                clim_rates = (
                    fit_climatology_rates(eligible_t0s, eligible_gt, eligible_elevs)
                    if len(eligible_t0s) >= 3
                    else None
                )

                # B-01: Historical pairs NEVER query remote HTTP endpoints & NEVER earn reward/weights!
                forecasts = self._collect_forecasts(ch, allow_remote=False, allow_local=True)
                if forecasts:
                    commit_blk = None
                    settle_blk = None
                    if cur_block is not None:
                        commit_blk = max(1, cur_block - int((now_utc - ch_t0_dt).total_seconds() // 12))
                        settle_blk = max(1, cur_block - int((now_utc - t1_dt).total_seconds() // 12))

                    settlement, _ = settle_round(
                        challenge=ch,
                        forecasts=forecasts,
                        ground_truth_grid_t1=gt_grid,
                        t1_utc=t1_iso,
                        prior_ema_scores=self.ema_scores,
                        cloud_cover_pct=t1_cloud,
                        cloud_data_status=cloud_status,
                        commit_block=commit_blk,
                        settle_block=settle_blk,
                        distance_rates=clim_rates,
                        pooled_stats=None,
                        miner_round_counts=None,
                        expected_uids=expected_uids,
                        expected_miner_meta=expected_meta,
                        commit_block_estimated=(cur_block is not None),
                        settlement_mode="historical_bootstrap",
                        reward_enabled=False,
                    )
                    settlement.t0_anchors = t0_anchors
                    verified_rounds.append(settlement)
                    emitted_boot += 1
                    self.receipt_store.mark_settled(
                        ch.round_id,
                        [fc.uid for fc in forecasts],
                        {"t1_utc": t1_iso, "voided": settlement.voided, "mode": "historical_bootstrap"},
                    )

                    if hist_eligible and not settlement.voided:
                        past_challenges.append((t1_dt, ch))
                        past_truths.append(gt_grid)
                        past_t0s.append(ch.fire_grid_t0)
                        past_elevs.append(ch.elevation_grid or None)
                    if not settlement.voided:
                        for ms in settlement.miner_scores:
                            if ms.source == "missing":
                                continue
                            bootstrap_skill.setdefault(ms.uid, []).append(ms.skill_vs_static)
                elif hist_eligible:
                    # No local forecasts to score, but the verified pair still belongs in history
                    past_challenges.append((t1_dt, ch))
                    past_truths.append(gt_grid)
                    past_t0s.append(ch.fire_grid_t0)
                    past_elevs.append(ch.elevation_grid or None)
            else:
                # Rehydrate completed non-occluded, non-static historical pairs for zero-lookahead ML/climatology fitting
                if hist_eligible:
                    past_challenges.append((t1_dt, ch))
                    past_truths.append(gt_grid)
                    past_t0s.append(ch.fire_grid_t0)
                    past_elevs.append(ch.elevation_grid or None)

        self._sync_state_to_store()

        # Compute final normalized weights from persistent LIVE pre-committed EMA reputation only
        all_uids = self.all_known_uids()
        total_ema = sum(max(0.0, float(self.ema_scores.get(u, 0.0))) for u in all_uids)
        norm_weights = {
            u: (max(0.0, float(self.ema_scores.get(u, 0.0))) / total_ema if total_ema > 1e-12 else 0.0)
            for u in all_uids
        }

        # 3. Optional live Testnet weight submission (only when explicitly enabled by owner)
        tx_result: WeightSubmissionResult | None = None
        submission_meta: dict[str, Any] = dict(self.last_weight_submission)
        if submit_on_chain and self.chain_client is not None and self.chain_client.netuid is not None:
            tx_result, submission_meta = self._submit_cycle_weights(
                all_uids=all_uids,
                norm_weights=norm_weights,
                cur_block=cur_block,
            )
            self.last_weight_submission = dict(submission_meta)
            self._sync_state_to_store()
            # §3 #13: Attach set_weights_tx ONLY to a genuine pre_committed round settled in this cycle
            pre_committed_rounds = [r for r in verified_rounds if r.settlement_mode == "pre_committed"]
            if pre_committed_rounds and tx_result is not None and tx_result.extrinsic_id:
                pre_committed_rounds[-1].set_weights_tx = tx_result.extrinsic_id

        # 4. Generate LIVE 12-hour forward forecasts and persist PRE-OUTCOME RECEIPTS for future settlement (B-01!)
        live_forecasts: list[dict[str, Any]] = []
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
            elev_grid = fetch_elevation_grid(lat0, lon0, fire_grid_t0=g0)
            fuel_grid = fetch_fuel_grid(lat0, lon0)

            # §3 #15: Strict zero-lookahead refit before live inference (ONLY pairs with T1 <= live T0)
            live_t0_dt = last_pass.dt if last_pass.dt.tzinfo else last_pass.dt.replace(tzinfo=timezone.utc)
            live_elig_ch = []
            live_elig_gt = []
            live_elig_t0 = []
            live_elig_el = []
            for (pt1_dt, pch), pgt, pt0g, pel in zip(past_challenges, past_truths, past_t0s, past_elevs):
                if pt1_dt <= live_t0_dt and pt1_dt <= now_utc:
                    live_elig_ch.append(pch)
                    live_elig_gt.append(pgt)
                    live_elig_t0.append(pt0g)
                    live_elig_el.append(pel)
            for mm in ml_miners:
                if len(live_elig_ch) >= 4:
                    mm.fit_from_history(live_elig_ch, live_elig_gt)
                else:
                    mm.reset()
            live_clim_rates = (
                fit_climatology_rates(live_elig_t0, live_elig_gt, live_elig_el)
                if len(live_elig_t0) >= 3
                else None
            )

            live_rid = generate_round_id(c.cluster_id, last_pass.dt, prefix="LIVE-", horizon_hours=12.0)
            existing_pending = self.receipt_store.get_pending_challenge(
                live_rid,
                cluster_id=c.cluster_id,
                t0_utc=format_utc_z(last_pass.dt),
                horizon_hours=12.0,
            )
            already_settled = self.receipt_store.is_event_settled(
                live_rid,
                cluster_id=c.cluster_id,
                t0_utc=format_utc_z(last_pass.dt),
                horizon_hours=12.0,
            )

            if already_settled and existing_pending is None:
                # Event already settled and no open round: nothing miners committed to can be shown.
                # Skip instead of publishing a climatology-only "consensus" with zero miner forecasts.
                continue

            accepted_fcs: list[MinerForecast] = []
            if existing_pending is not None:
                # Idempotent cron re-run: reuse the EXACT persisted challenge (nonce, deadline, challenge_hash)
                ch_live, existing_receipts = existing_pending
                existing_uids = {int(r.uid) for r in existing_receipts}
                accepted_fcs.extend(
                    self.receipt_store.receipts_to_forecasts(existing_receipts, challenge=ch_live)
                )
                # Only query additional miners if the commit window has not yet been closed/sealed
                if not self.receipt_store.is_commit_window_closed(ch_live.round_id, now_utc=now_utc):
                    new_fcs = self._collect_forecasts(ch_live, allow_remote=True, allow_local=True)
                    for fc in new_fcs:
                        if int(fc.uid) in existing_uids:
                            continue
                        ok_rec, _, _ = self.receipt_store.record_receipt(
                            challenge=ch_live,
                            forecast=fc,
                            received_at_utc=fc.received_at_utc or now_utc,
                            commit_block=cur_block,
                        )
                        if ok_rec:
                            accepted_fcs.append(fc)
                    if accepted_fcs:
                        self.receipt_store.seal_challenge(ch_live.round_id, sealed_at_utc=now_utc)
            else:
                ch_live = FireChallenge(
                    round_id=live_rid,
                    cluster_id=c.cluster_id,
                    region=c.region,
                    center_lat=lat0,
                    center_lon=lon0,
                    t0_utc=format_utc_z(last_pass.dt),
                    horizon_hours=12.0,
                    grid_size=GRID_SIZE,
                    cell_size_km=CELL_SIZE_KM,
                    fire_grid_t0=g0,
                    frp_grid_t0=frp0,
                    elevation_grid=elev_grid,
                    weather=wx_fwd,
                    active_pixel_count=len(last_pass.detections),
                    max_frp=last_pass.max_frp,
                    location_name=loc_name,
                    netuid=netuid_val,
                    validator_hotkey=val_hk,
                    fuel_grid=fuel_grid,
                )
                if not already_settled:
                    self.receipt_store.register_challenge(ch_live, t0_anchors=t0_anchors, commit_block=cur_block)
                    fcs = self._collect_forecasts(ch_live, allow_remote=True, allow_local=True)
                    # B-01 #2: Persist valid pre-outcome receipts FIRST; exclude any post-deadline/rejected
                    # forecast from BOTH settlement AND published live consensus!
                    for fc in fcs:
                        ok_rec, _, _ = self.receipt_store.record_receipt(
                            challenge=ch_live,
                            forecast=fc,
                            received_at_utc=fc.received_at_utc or now_utc,
                            commit_block=cur_block,
                        )
                        if ok_rec:
                            accepted_fcs.append(fc)
                    if accepted_fcs:
                        # Seal commit window after synchronous fan-out so late cross-run copies/retries are rejected
                        self.receipt_store.seal_challenge(ch_live.round_id, sealed_at_utc=now_utc)

            consensus = build_consensus_grid(
                accepted_fcs,
                norm_weights,
                fire_grid_t0=g0,
                elevation_grid=elev_grid,
                distance_rates=live_clim_rates,
            )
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

            # B-13: Real weighted pairwise agreement across accepted weighted miners (None if <2)
            agreement_pct = compute_miner_agreement(accepted_fcs, norm_weights, consensus)

            # Seal individual miner prob_grids publicly while the global commit window is open
            # (prevents cross-validator and cross-run forecast copying / griefing attacks)
            commit_deadline_dt = self.receipt_store.deadline_for_challenge(ch_live)
            grids_sealed = now_utc <= commit_deadline_dt

            live_forecasts.append(
                {
                    "round_id": ch_live.round_id,
                    "challenge_hash": ch_live.compute_challenge_hash(),
                    "cluster_id": c.cluster_id,
                    "region": c.region,
                    "location_name": loc_name,
                    "center_lat": round(lat0, 5),
                    "center_lon": round(lon0, 5),
                    "hotspot_lat": round(peak_det.lat, 5),
                    "hotspot_lon": round(peak_det.lon, 5),
                    "t0_anchors": t0_anchors,
                    "t0_utc": format_utc_z(last_pass.dt),
                    "commit_deadline_utc": format_utc_z(commit_deadline_dt),
                    "next_pass_eta_utc": format_utc_z(last_pass.dt + timedelta(hours=6)),
                    "next_pass_eta_estimated": True,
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
                            "source": fc.source,
                            "weight": round(norm_weights.get(fc.uid, 0.0), 4),
                            "commitment_hash": fc.commitment_hash,
                            "prob_grid": None if grids_sealed else fc.prob_grid,
                            "prob_grid_sealed": grids_sealed,
                        }
                        for fc in accepted_fcs
                    ],
                }
            )

        # 5. Build Miner Leaderboard across ALL known miners (local + dynamic external metagraph UIDs)
        # Live avg_skill_vs_static & rounds_scored reflect ONLY rewarded pre_committed rounds;
        # historical_bootstrap skill is exposed separately as `diagnostic_bootstrap_skill` (§3).
        leaderboard = []
        total_static_brier = sum(static_briers)
        for uid in all_uids:
            briers = per_miner_brier.get(uid, [])
            ps = self.pooled_stats.get(uid)
            if ps and ps.get("brier_count", 0.0) > 0.0:
                avg_brier = ps["brier_sum"] / ps["brier_count"]
            elif briers:
                avg_brier = sum(briers) / len(briers)
            else:
                avg_brier = 0.0
            if ps and ps.get("base_proper_sum", 0.0) > 1e-9:
                pooled_skill = ps["proper_gain_sum"] / ps["base_proper_sum"]
            elif briers and total_static_brier > 1e-9:
                pooled_skill = 1.0 - (sum(briers) / total_static_brier)
            else:
                pooled_skill = 0.0
            b_skills = bootstrap_skill.get(uid, [])
            diag_boot_skill = round(sum(b_skills) / len(b_skills), 4) if b_skills else None
            m_name, m_fam = self.miner_meta.get(uid, (f"Miner-{uid}", "External Bittensor Miner"))
            leaderboard.append(
                {
                    "uid": uid,
                    "hotkey": self.remote_hotkeys.get(uid, ""),
                    "miner_name": m_name,
                    "model_family": m_fam,
                    "source": "remote" if uid in self.remote_endpoints else "local",
                    "avg_brier": round(avg_brier, 5),
                    "avg_skill_vs_static": round(pooled_skill, 4),
                    "diagnostic_bootstrap_skill": diag_boot_skill,
                    "ema_score": round(float(self.ema_scores.get(uid, 0.0)), 5),
                    "normalized_weight": round(float(norm_weights.get(uid, 0.0)), 5),
                    "rounds_scored": int(self.miner_round_counts.get(uid, 0)),
                }
            )
        leaderboard.sort(
            key=lambda x: (x["normalized_weight"], x["avg_skill_vs_static"], -x["avg_brier"]),
            reverse=True,
        )

        non_void = [r for r in verified_rounds if not r.voided]
        return {
            "generated_at_utc": format_utc_z(now_utc.replace(microsecond=0)),
            "subnet_status": {
                "name": "FireSpread",
                "phase_1_region": "Australia (NASA FIRMS NOAA-20 + NOAA-21 VIIRS 375m)",
                "network": self.chain_client.network if self.chain_client else "test",
                "netuid": self.chain_client.netuid if self.chain_client else None,
                "current_block": cur_block,
                "last_weights_tx": (
                    tx_result.extrinsic_id
                    if tx_result is not None and tx_result.extrinsic_id
                    else submission_meta.get("last_success_tx")
                ),
                "last_weights_mode": (
                    tx_result.mode
                    if tx_result is not None
                    else str(submission_meta.get("last_success_mode") or "pending_testnet_slot")
                ),
                "last_weights_block": (
                    tx_result.block
                    if tx_result is not None and tx_result.block is not None
                    else submission_meta.get("last_success_block")
                ),
                "last_weights_fallback": bool(
                    submission_meta.get("last_attempt_fallback")
                    if tx_result is not None
                    else submission_meta.get("last_success_fallback")
                ),
                "last_weights_fallback_reason": submission_meta.get("last_fallback_reason"),
                "last_submitted_weights": submission_meta.get("last_submitted_weights")
                or submission_meta.get("last_success_weights"),
                "weights_submission_skipped_reason": submission_meta.get("last_skip_reason"),
                "total_detections_7d": len(detections),
                "detections_24h": len(det_24h),
                "latest_satellite_utc": format_utc_z(latest_det_dt),
                "active_clusters_count": len(clusters),
                "verified_rounds_count": len(non_void),
                "voided_cloud_rounds": len(verified_rounds) - len(non_void),
                "remote_hits": self.remote_hits,
                "remote_misses": self.remote_misses,
                "remote_targets_queried": self.remote_targets_queried,
                "zero_remote_miners_answered": bool(self.remote_targets_queried > 0 and self.remote_hits == 0),
                "remote_queries_signed": self.network_client.validator_keypair is not None,
                "discovery_error": self.discovery_error,
                "last_weights_success": (
                    None
                    if tx_result is None
                    else bool(tx_result.success)
                ),
                "last_weights_attempted": tx_result is not None,
                "last_weights_error": self.last_weights_error,
                "pending_receipt_rounds": len(self.receipt_store.pending_rounds),
            },
            "miner_leaderboard": leaderboard,
            "live_forecasts": live_forecasts,
            "verified_rounds": [r.to_dict() for r in reversed(verified_rounds)],
        }
