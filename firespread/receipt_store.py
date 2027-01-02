"""Persistent Validator Receipt-Store & Reputation State (B-01 + B-13).

Guarantees:
1. Pre-outcome commitment: forecasts are only accepted and stored BEFORE
   `t0_utc + horizon_hours - margin` (default 30 min safety margin). Any late/lookahead
   forecast arriving after the deadline or after ground-truth T1 is strictly rejected.
2. Idempotent settlement: each `(round_id, uid)` and `round_id` is settled at most once
   across validator restarts.
3. Persistent EMA reputation, newcomer ramp counts, and pooled scoring accumulators across cycles.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from firespread.config import (
    COMMIT_DEADLINE_MARGIN_S,
    COMMIT_MAX_DELAY_AFTER_T0_S,
    MIN_COMMIT_LEAD_TIME_S,
)
from firespread.protocol import FireChallenge, ForecastReceipt, MinerForecast, WeatherContext
from firespread.runtime import CorruptValidatorStateError


def _parse_utc(iso_str: str) -> datetime:
    dt = datetime.fromisoformat(iso_str)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class ValidatorReceiptStore:
    """Atomic JSON-backed store for pre-outcome forecast receipts and persistent validator state."""

    def __init__(
        self,
        state_path: Path | str | None = None,
        deadline_margin_s: float = COMMIT_DEADLINE_MARGIN_S,
        min_lead_time_s: float = MIN_COMMIT_LEAD_TIME_S,
        max_commit_delay_s: float = COMMIT_MAX_DELAY_AFTER_T0_S,
    ) -> None:
        self.state_path = Path(state_path) if state_path is not None else None
        self.deadline_margin_s = float(deadline_margin_s)
        self.min_lead_time_s = float(min_lead_time_s)
        self.max_commit_delay_s = float(max_commit_delay_s)
        self.pending_rounds: dict[str, dict[str, Any]] = {}
        self.settled_rounds: dict[str, dict[str, Any]] = {}
        self.settled_receipt_keys: set[str] = set()
        self.settled_event_keys: set[str] = set()
        self.ema_scores: dict[int, float] = {}
        self.miner_round_counts: dict[int, int] = {}
        self.pooled_stats: dict[int, dict[str, float]] = {}
        self.uid_hotkeys: dict[int, str] = {}
        self.weight_submission: dict[str, Any] = {}
        if self.state_path is not None:
            self.load()

    @staticmethod
    def _event_key(cluster_id: str, t0_utc: str, horizon_hours: float) -> str:
        try:
            ts = _parse_utc(t0_utc).strftime("%Y%m%d%H%M")
        except Exception:
            ts = str(t0_utc)
        return f"{cluster_id}|{ts}|H{int(round(float(horizon_hours)))}"

    @staticmethod
    def _reconstruct_challenge(ch_d: dict[str, Any]) -> FireChallenge:
        wx_d = ch_d["weather"]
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
            cloud_data_status=str(wx_d.get("cloud_data_status", "observed")),
            vpd_kpa=float(wx_d["vpd_kpa"]) if wx_d.get("vpd_kpa") is not None else None,
            soil_moisture=float(wx_d["soil_moisture"]) if wx_d.get("soil_moisture") is not None else None,
        )
        return FireChallenge(
            round_id=str(ch_d["round_id"]),
            cluster_id=str(ch_d["cluster_id"]),
            region=str(ch_d["region"]),
            center_lat=float(ch_d["center_lat"]),
            center_lon=float(ch_d["center_lon"]),
            t0_utc=str(ch_d["t0_utc"]),
            horizon_hours=float(ch_d["horizon_hours"]),
            grid_size=int(ch_d["grid_size"]),
            cell_size_km=float(ch_d["cell_size_km"]),
            fire_grid_t0=ch_d["fire_grid_t0"],
            frp_grid_t0=ch_d["frp_grid_t0"],
            elevation_grid=ch_d["elevation_grid"],
            weather=wx,
            active_pixel_count=int(ch_d.get("active_pixel_count", 0)),
            max_frp=float(ch_d.get("max_frp", 0.0)),
            location_name=str(ch_d.get("location_name", "")),
            nonce=str(ch_d.get("nonce", "")),
            deadline_utc=str(ch_d.get("deadline_utc", "")),
            netuid=int(ch_d.get("netuid", 781)),
            validator_hotkey=str(ch_d.get("validator_hotkey", "")),
            fuel_grid=ch_d.get("fuel_grid"),
        )

    def load(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CorruptValidatorStateError(
                f"Corrupt validator state file {self.state_path}: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise CorruptValidatorStateError(
                f"Corrupt validator state file {self.state_path}: expected a JSON object"
            )
        self.pending_rounds = dict(raw.get("pending_rounds", {}))
        self.settled_rounds = dict(raw.get("settled_rounds", {}))
        self.settled_receipt_keys = set(raw.get("settled_receipt_keys", []))
        self.settled_event_keys = set(raw.get("settled_event_keys", []))
        for summary in self.settled_rounds.values():
            if isinstance(summary, dict) and summary.get("event_key"):
                self.settled_event_keys.add(str(summary["event_key"]))
        self.ema_scores = {int(k): float(v) for k, v in raw.get("ema_scores", {}).items()}
        self.miner_round_counts = {int(k): int(v) for k, v in raw.get("miner_round_counts", {}).items()}
        self.pooled_stats = {
            int(k): {sk: float(sv) for sk, sv in v.items()}
            for k, v in raw.get("pooled_stats", {}).items()
            if isinstance(v, dict)
        }
        # Migration: older state files have no uid_hotkeys map. Leave it empty so the
        # first observed hotkey is recorded without wiping historical reputation.
        self.uid_hotkeys = {
            int(k): str(v)
            for k, v in raw.get("uid_hotkeys", {}).items()
            if str(v).strip()
        }
        raw_submission = raw.get("weight_submission", {})
        self.weight_submission = dict(raw_submission) if isinstance(raw_submission, dict) else {}

    def save(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pending_rounds": self.pending_rounds,
            "settled_rounds": self.settled_rounds,
            "settled_receipt_keys": sorted(self.settled_receipt_keys),
            "settled_event_keys": sorted(self.settled_event_keys),
            "ema_scores": {str(k): v for k, v in self.ema_scores.items()},
            "miner_round_counts": {str(k): v for k, v in self.miner_round_counts.items()},
            "pooled_stats": {str(k): v for k, v in self.pooled_stats.items()},
            "uid_hotkeys": {str(k): v for k, v in self.uid_hotkeys.items()},
            "weight_submission": dict(self.weight_submission),
        }
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def deadline_for_challenge(self, challenge: FireChallenge) -> datetime:
        t0_dt = _parse_utc(challenge.t0_utc)
        horizon_s = max(0.0, float(challenge.horizon_hours) * 3600.0)
        eff_margin_s = max(self.deadline_margin_s, min(self.min_lead_time_s, 0.25 * horizon_s))
        computed = t0_dt + timedelta(seconds=max(0.0, horizon_s - eff_margin_s))
        if self.max_commit_delay_s > 0.0:
            computed = min(computed, t0_dt + timedelta(seconds=self.max_commit_delay_s))
        if challenge.deadline_utc:
            try:
                explicit = _parse_utc(challenge.deadline_utc)
                return min(explicit, computed)
            except Exception:
                pass
        return computed

    def seal_challenge(self, round_id: str, sealed_at_utc: datetime | str | None = None) -> bool:
        """Permanently close the commit window for an open challenge so no cross-run late commits are accepted."""
        entry = self.pending_rounds.get(round_id)
        if entry is None:
            return False
        if entry.get("commit_closed"):
            return True
        sealed_dt = (
            _parse_utc(sealed_at_utc)
            if isinstance(sealed_at_utc, str)
            else (sealed_at_utc.astimezone(timezone.utc) if isinstance(sealed_at_utc, datetime) else datetime.now(timezone.utc))
        )
        entry["commit_closed"] = True
        entry["commit_closed_at_utc"] = sealed_dt.isoformat()
        self.save()
        return True

    def is_commit_window_closed(self, round_id: str, now_utc: datetime | str | None = None) -> bool:
        """True if this validator sealed the round OR the challenge commit deadline has passed."""
        entry = self.pending_rounds.get(round_id)
        if entry is None:
            return round_id in self.settled_rounds
        if entry.get("commit_closed"):
            return True
        now_dt = (
            _parse_utc(now_utc)
            if isinstance(now_utc, str)
            else (now_utc.astimezone(timezone.utc) if isinstance(now_utc, datetime) else datetime.now(timezone.utc))
        )
        ch_d = entry.get("challenge")
        if isinstance(ch_d, dict):
            try:
                return now_dt > self.deadline_for_challenge(self._reconstruct_challenge(ch_d))
            except Exception:
                pass
        dl_iso = entry.get("deadline_utc")
        if dl_iso:
            try:
                return now_dt > _parse_utc(str(dl_iso))
            except Exception:
                pass
        return False

    def _find_pending_by_event_key(self, ev_key: str) -> tuple[str, dict[str, Any]] | None:
        for rid, entry in self.pending_rounds.items():
            if entry.get("event_key") == ev_key:
                return rid, entry
            ch_d = entry.get("challenge")
            if isinstance(ch_d, dict):
                ek = self._event_key(str(ch_d.get("cluster_id", "")), str(ch_d.get("t0_utc", "")), float(ch_d.get("horizon_hours", 12.0)))
                if ek == ev_key:
                    return rid, entry
        return None

    def is_event_settled(self, round_id: str, cluster_id: str, t0_utc: str, horizon_hours: float = 12.0) -> bool:
        if round_id in self.settled_rounds:
            return True
        return self._event_key(cluster_id, t0_utc, horizon_hours) in self.settled_event_keys

    def has_cluster_t0_round(self, cluster_id: str, t0_utc: str) -> bool:
        """True if ANY LIVE-* or HIST-* round for this (cluster_id, t0_utc) is settled or pending."""
        try:
            ts = _parse_utc(t0_utc).strftime("%Y%m%d%H%M")
        except Exception:
            ts = str(t0_utc)
        ev_prefix = f"{cluster_id}|{ts}|"
        hist_id = f"HIST-{cluster_id}-{ts}"
        live_prefix = f"LIVE-{cluster_id}-{ts}"
        if hist_id in self.settled_rounds:
            return True
        if any(k.startswith(ev_prefix) for k in self.settled_event_keys):
            return True
        if any(rid.startswith(live_prefix) for rid in self.settled_rounds):
            return True
        for rid, entry in self.pending_rounds.items():
            if rid.startswith(live_prefix):
                return True
            if str(entry.get("event_key", "")).startswith(ev_prefix):
                return True
        return False

    def get_pending_challenge(
        self,
        round_id: str,
        cluster_id: str | None = None,
        t0_utc: str | None = None,
        horizon_hours: float = 12.0,
    ) -> tuple[FireChallenge, list[ForecastReceipt]] | None:
        entry = self.pending_rounds.get(round_id)
        if entry is None and cluster_id is not None and t0_utc is not None:
            found = self._find_pending_by_event_key(self._event_key(cluster_id, t0_utc, horizon_hours))
            if found is not None:
                entry = found[1]
        if entry is None:
            return None
        ch = self._reconstruct_challenge(entry["challenge"])
        receipts = [ForecastReceipt.from_dict(r) for r in entry.get("receipts", {}).values()]
        return ch, receipts

    def register_challenge(
        self,
        challenge: FireChallenge,
        t0_anchors: dict[str, list[float]] | None = None,
        commit_block: int | None = None,
    ) -> str:
        """Register an open challenge idempotently by round_id AND (cluster, t0, horizon) event_key (B-01)."""
        ch_hash = challenge.compute_challenge_hash()
        ev_key = self._event_key(challenge.cluster_id, challenge.t0_utc, challenge.horizon_hours)
        if challenge.round_id in self.settled_rounds or ev_key in self.settled_event_keys:
            return ch_hash
        if challenge.round_id in self.pending_rounds:
            return str(self.pending_rounds[challenge.round_id].get("challenge_hash", ch_hash))
        existing = self._find_pending_by_event_key(ev_key)
        if existing is not None:
            return str(existing[1].get("challenge_hash", ch_hash))

        self.pending_rounds[challenge.round_id] = {
            "challenge": challenge.to_dict(),
            "challenge_hash": ch_hash,
            "event_key": ev_key,
            "deadline_utc": self.deadline_for_challenge(challenge).isoformat(),
            "commit_block": commit_block,
            "t0_anchors": t0_anchors or {},
            "receipts": {},
        }
        self.save()
        return ch_hash

    def _verify_receipt_integrity(
        self,
        receipt: ForecastReceipt,
        challenge: FireChallenge | None,
        t1_dt: datetime | None = None,
    ) -> tuple[bool, str]:
        """Verify receipt commitment hash, pre-outcome timing, anti-backdate bounds, and sr25519 signature (B-01)."""
        try:
            rec_dt = _parse_utc(receipt.received_at_utc)
            dl_dt = _parse_utc(receipt.deadline_utc)
            t0_dt = _parse_utc(receipt.t0_utc)
            sub_dt = _parse_utc(receipt.submitted_at_utc)
        except Exception:
            return False, "invalid_receipt_timestamp"

        if rec_dt > dl_dt:
            return False, f"late_after_deadline ({rec_dt.isoformat()} > {dl_dt.isoformat()})"
        if t1_dt is not None:
            if rec_dt >= t1_dt:
                return False, f"received_after_t1 ({rec_dt.isoformat()} >= {t1_dt.isoformat()})"
            gap_s = (t1_dt - t0_dt).total_seconds()
            eff_lead_s = min(self.min_lead_time_s, max(0.0, gap_s - 1800.0))
            if eff_lead_s > 0.0 and rec_dt > t1_dt - timedelta(seconds=eff_lead_s):
                return (
                    False,
                    f"insufficient_lead_time_before_t1 ({rec_dt.isoformat()} within {eff_lead_s:.0f}s of {t1_dt.isoformat()})",
                )

        # Reject backdated or future-dated submitted_at_utc relative to t0 / received_at / deadline
        if sub_dt > dl_dt:
            return False, "submitted_after_deadline"
        if sub_dt > rec_dt + timedelta(seconds=60):
            return False, "submitted_in_future_vs_received"
        if sub_dt < t0_dt - timedelta(minutes=10):
            return False, "submitted_backdated_before_t0"
        if t1_dt is not None and sub_dt >= t1_dt:
            return False, "submitted_after_t1"

        # Verify commitment hash matches prob_grid
        fc_check = MinerForecast(
            uid=receipt.uid,
            hotkey=receipt.hotkey,
            miner_name=receipt.miner_name,
            model_family=receipt.model_family,
            round_id=receipt.round_id,
            prob_grid=receipt.prob_grid,
            latency_ms=receipt.latency_ms,
            submitted_at_utc=receipt.submitted_at_utc,
            commitment_hash="",
            source=receipt.source,
            arrival_ms=receipt.arrival_ms,
            signature=receipt.signature,
            challenge_hash=receipt.challenge_hash,
            received_at_utc=receipt.received_at_utc,
        )
        if fc_check.compute_commitment_hash() != receipt.commitment_hash:
            return False, "commitment_hash_mismatch"

        if challenge is not None:
            expected_ch_hash = challenge.compute_challenge_hash()
            if receipt.challenge_hash != expected_ch_hash:
                return False, "challenge_hash_mismatch"

        # Cryptographically verify sr25519 signature for ALL remote receipts or any receipt carrying a signature
        if receipt.source == "remote" or bool(receipt.signature):
            if not receipt.signature:
                return False, "missing_remote_signature"
            from firespread.network import verify_forecast_signature

            netuid = int(challenge.netuid) if challenge is not None else 781
            val_hk = str(challenge.validator_hotkey) if challenge is not None else ""
            nonce = str(challenge.nonce) if challenge is not None else ""
            dl_sig = str(challenge.deadline_utc) if (challenge is not None and challenge.deadline_utc) else receipt.deadline_utc
            sig_ok = verify_forecast_signature(
                hotkey_ss58=receipt.hotkey,
                round_id=receipt.round_id,
                uid=receipt.uid,
                commitment_hash=receipt.commitment_hash,
                submitted_at_utc=receipt.submitted_at_utc,
                signature_hex=receipt.signature,
                challenge_hash=receipt.challenge_hash,
                netuid=netuid,
                validator_hotkey=val_hk,
                nonce=nonce,
                deadline_utc=dl_sig,
            )
            if not sig_ok:
                return False, "invalid_receipt_signature"

        return True, "ok"

    def record_receipt(
        self,
        challenge: FireChallenge,
        forecast: MinerForecast,
        received_at_utc: datetime | str | None = None,
        commit_block: int | None = None,
    ) -> tuple[bool, str, ForecastReceipt | None]:
        """Validate pre-outcome timing, signature & integrity, then persist an immutable receipt."""
        ev_key = self._event_key(challenge.cluster_id, challenge.t0_utc, challenge.horizon_hours)
        if challenge.round_id in self.settled_rounds or ev_key in self.settled_event_keys:
            return False, "round_already_settled", None

        rec_key = f"{challenge.round_id}:{forecast.uid}"
        if rec_key in self.settled_receipt_keys:
            return False, "receipt_already_settled", None

        existing_ev = self._find_pending_by_event_key(ev_key)
        if existing_ev is not None and existing_ev[0] != challenge.round_id:
            return False, "duplicate_event_round", None

        open_entry = self.pending_rounds.get(challenge.round_id)
        if open_entry is not None and open_entry.get("commit_closed"):
            return False, "commit_window_closed", None

        now_dt = (
            _parse_utc(received_at_utc)
            if isinstance(received_at_utc, str)
            else (received_at_utc.astimezone(timezone.utc) if isinstance(received_at_utc, datetime) else datetime.now(timezone.utc))
        )
        deadline_dt = self.deadline_for_challenge(challenge)
        if now_dt > deadline_dt:
            return False, f"late_after_deadline ({now_dt.isoformat()} > {deadline_dt.isoformat()})", None

        if forecast.round_id != challenge.round_id:
            return False, "round_id_mismatch", None

        ch_hash = challenge.compute_challenge_hash()
        if forecast.challenge_hash and forecast.challenge_hash != ch_hash:
            return False, "challenge_hash_mismatch", None

        expected_commit = forecast.compute_commitment_hash()
        if forecast.commitment_hash != expected_commit:
            return False, "commitment_hash_mismatch", None

        receipt = ForecastReceipt(
            round_id=challenge.round_id,
            challenge_hash=ch_hash,
            cluster_id=challenge.cluster_id,
            t0_utc=challenge.t0_utc,
            horizon_hours=challenge.horizon_hours,
            deadline_utc=deadline_dt.isoformat(),
            uid=int(forecast.uid),
            hotkey=forecast.hotkey,
            miner_name=forecast.miner_name,
            model_family=forecast.model_family,
            commitment_hash=expected_commit,
            signature=forecast.signature,
            submitted_at_utc=forecast.submitted_at_utc,
            received_at_utc=now_dt.isoformat(),
            latency_ms=float(forecast.latency_ms),
            arrival_ms=float(forecast.arrival_ms if forecast.arrival_ms is not None else forecast.latency_ms),
            source=forecast.source,
            prob_grid=forecast.prob_grid,
            commit_block=commit_block,
        )

        ok_sig, reason = self._verify_receipt_integrity(receipt, challenge=challenge)
        if not ok_sig:
            return False, reason, None

        self.register_challenge(challenge, commit_block=commit_block)
        entry = self.pending_rounds.get(challenge.round_id)
        if entry is None:
            return False, "round_not_open", None
        uid_key = str(int(forecast.uid))
        if uid_key in entry["receipts"]:
            # Idempotent: keep the earliest valid commitment for (round_id, uid)
            return False, "duplicate_receipt_for_uid", None

        entry["receipts"][uid_key] = receipt.to_dict()
        self.save()
        return True, "accepted", receipt

    def get_pending_challenges_with_receipts(self) -> list[tuple[FireChallenge, list[ForecastReceipt], dict[str, Any]]]:
        """Return all unsettled pending rounds that have at least one valid pre-outcome receipt."""
        out: list[tuple[FireChallenge, list[ForecastReceipt], dict[str, Any]]] = []
        for round_id, entry in list(self.pending_rounds.items()):
            if round_id in self.settled_rounds:
                continue
            ev_key = entry.get("event_key")
            if ev_key and ev_key in self.settled_event_keys:
                continue
            raw_receipts = entry.get("receipts", {})
            if not raw_receipts:
                continue
            ch = self._reconstruct_challenge(entry["challenge"])
            receipts = [ForecastReceipt.from_dict(r) for r in raw_receipts.values()]
            out.append((ch, receipts, entry))
        return out

    def receipts_to_forecasts(
        self,
        receipts: list[ForecastReceipt],
        t1_utc: datetime | str | None = None,
        challenge: FireChallenge | None = None,
    ) -> list[MinerForecast]:
        """Convert stored receipts to MinerForecasts, re-verifying signatures & pre-outcome bounds (B-01)."""
        t1_dt = (
            (_parse_utc(t1_utc) if isinstance(t1_utc, str) else t1_utc.astimezone(timezone.utc))
            if t1_utc is not None
            else None
        )
        valid: list[MinerForecast] = []
        for r in receipts:
            rec_key = f"{r.round_id}:{r.uid}"
            if rec_key in self.settled_receipt_keys:
                continue
            ok, _ = self._verify_receipt_integrity(r, challenge=challenge, t1_dt=t1_dt)
            if not ok:
                continue
            fc = MinerForecast(
                uid=r.uid,
                hotkey=r.hotkey,
                miner_name=r.miner_name,
                model_family=r.model_family,
                round_id=r.round_id,
                prob_grid=r.prob_grid,
                latency_ms=r.latency_ms,
                submitted_at_utc=r.submitted_at_utc,
                commitment_hash=r.commitment_hash,
                source=r.source,
                arrival_ms=r.arrival_ms,
                signature=r.signature,
                challenge_hash=r.challenge_hash,
                received_at_utc=r.received_at_utc,
            )
            valid.append(fc)
        return valid

    def bind_uid_hotkey(self, uid: int, hotkey: str) -> bool:
        """Record the hotkey currently occupying `uid`.

        Returns True when a previously persisted hotkey changed and reputation for
        that UID was reset. Missing historical mappings are treated as a migration
        and do not reset scores.
        """
        uid_i = int(uid)
        hk = str(hotkey or "").strip()
        if not hk:
            return False
        previous = str(self.uid_hotkeys.get(uid_i, "")).strip()
        reset = bool(previous and previous != hk)
        if reset:
            self.ema_scores.pop(uid_i, None)
            self.miner_round_counts.pop(uid_i, None)
            self.pooled_stats.pop(uid_i, None)
        self.uid_hotkeys[uid_i] = hk
        return reset

    def mark_settled(
        self,
        round_id: str,
        settled_uids: list[int],
        summary: dict[str, Any] | None = None,
        persist: bool = True,
    ) -> None:
        """Mark a round, its (cluster, t0, horizon) event_key, and scored (round_id, uid) pairs settled."""
        pending_entry = self.pending_rounds.pop(round_id, None)
        ev_key = None
        if pending_entry is not None:
            ev_key = pending_entry.get("event_key")
            if not ev_key and isinstance(pending_entry.get("challenge"), dict):
                ch_d = pending_entry["challenge"]
                ev_key = self._event_key(
                    str(ch_d.get("cluster_id", "")),
                    str(ch_d.get("t0_utc", "")),
                    float(ch_d.get("horizon_hours", 12.0)),
                )
        rec_summary = dict(summary) if summary else {"settled_at_utc": datetime.now(timezone.utc).isoformat()}
        if ev_key:
            rec_summary.setdefault("event_key", ev_key)
            self.settled_event_keys.add(ev_key)
        self.settled_rounds[round_id] = rec_summary
        for uid in settled_uids:
            self.settled_receipt_keys.add(f"{round_id}:{int(uid)}")
        if persist:
            self.save()

    def is_settled(self, round_id: str) -> bool:
        return round_id in self.settled_rounds

    def prune_expired_pending(self, now_utc: datetime | None = None, max_age_hours: float = 36.0) -> int:
        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        removed = 0
        for rid, entry in list(self.pending_rounds.items()):
            try:
                t0_dt = _parse_utc(entry["challenge"]["t0_utc"])
                if (now_dt - t0_dt).total_seconds() > max_age_hours * 3600.0:
                    self.pending_rounds.pop(rid, None)
                    removed += 1
            except Exception:
                continue
        if removed:
            self.save()
        return removed
