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

from firespread.config import COMMIT_DEADLINE_MARGIN_S
from firespread.protocol import FireChallenge, ForecastReceipt, MinerForecast, WeatherContext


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
    ) -> None:
        self.state_path = Path(state_path) if state_path is not None else None
        self.deadline_margin_s = float(deadline_margin_s)
        self.pending_rounds: dict[str, dict[str, Any]] = {}
        self.settled_rounds: dict[str, dict[str, Any]] = {}
        self.settled_receipt_keys: set[str] = set()
        self.ema_scores: dict[int, float] = {}
        self.miner_round_counts: dict[int, int] = {}
        self.pooled_stats: dict[int, dict[str, float]] = {}
        if self.state_path is not None:
            self.load()

    def load(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.pending_rounds = dict(raw.get("pending_rounds", {}))
        self.settled_rounds = dict(raw.get("settled_rounds", {}))
        self.settled_receipt_keys = set(raw.get("settled_receipt_keys", []))
        self.ema_scores = {int(k): float(v) for k, v in raw.get("ema_scores", {}).items()}
        self.miner_round_counts = {int(k): int(v) for k, v in raw.get("miner_round_counts", {}).items()}
        self.pooled_stats = {
            int(k): {sk: float(sv) for sk, sv in v.items()}
            for k, v in raw.get("pooled_stats", {}).items()
            if isinstance(v, dict)
        }

    def save(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pending_rounds": self.pending_rounds,
            "settled_rounds": self.settled_rounds,
            "settled_receipt_keys": sorted(self.settled_receipt_keys),
            "ema_scores": {str(k): v for k, v in self.ema_scores.items()},
            "miner_round_counts": {str(k): v for k, v in self.miner_round_counts.items()},
            "pooled_stats": {str(k): v for k, v in self.pooled_stats.items()},
        }
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def deadline_for_challenge(self, challenge: FireChallenge) -> datetime:
        t0_dt = _parse_utc(challenge.t0_utc)
        computed = t0_dt + timedelta(hours=float(challenge.horizon_hours)) - timedelta(seconds=self.deadline_margin_s)
        if challenge.deadline_utc:
            try:
                explicit = _parse_utc(challenge.deadline_utc)
                return min(explicit, computed)
            except Exception:
                pass
        return computed

    def register_challenge(
        self,
        challenge: FireChallenge,
        t0_anchors: dict[str, list[float]] | None = None,
        commit_block: int | None = None,
    ) -> str:
        """Register an open challenge before horizon expiry so pre-outcome receipts can attach to it."""
        ch_hash = challenge.compute_challenge_hash()
        if challenge.round_id in self.settled_rounds:
            return ch_hash
        if challenge.round_id not in self.pending_rounds:
            self.pending_rounds[challenge.round_id] = {
                "challenge": challenge.to_dict(),
                "challenge_hash": ch_hash,
                "deadline_utc": self.deadline_for_challenge(challenge).isoformat(),
                "commit_block": commit_block,
                "t0_anchors": t0_anchors or {},
                "receipts": {},
            }
            self.save()
        return ch_hash

    def record_receipt(
        self,
        challenge: FireChallenge,
        forecast: MinerForecast,
        received_at_utc: datetime | str | None = None,
        commit_block: int | None = None,
    ) -> tuple[bool, str, ForecastReceipt | None]:
        """Validate pre-outcome timing & integrity, then persist an immutable receipt."""
        if challenge.round_id in self.settled_rounds:
            return False, "round_already_settled", None

        rec_key = f"{challenge.round_id}:{forecast.uid}"
        if rec_key in self.settled_receipt_keys:
            return False, "receipt_already_settled", None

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

        ch_hash = self.register_challenge(challenge, commit_block=commit_block)
        if forecast.challenge_hash and forecast.challenge_hash != ch_hash:
            return False, "challenge_hash_mismatch", None

        expected_commit = forecast.compute_commitment_hash()
        if forecast.commitment_hash != expected_commit:
            return False, "commitment_hash_mismatch", None

        entry = self.pending_rounds[challenge.round_id]
        uid_key = str(int(forecast.uid))
        if uid_key in entry["receipts"]:
            # Idempotent: keep the earliest valid commitment for (round_id, uid)
            return False, "duplicate_receipt_for_uid", None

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
        entry["receipts"][uid_key] = receipt.to_dict()
        self.save()
        return True, "accepted", receipt

    def get_pending_challenges_with_receipts(self) -> list[tuple[FireChallenge, list[ForecastReceipt], dict[str, Any]]]:
        """Return all unsettled pending rounds that have at least one valid pre-outcome receipt."""
        out: list[tuple[FireChallenge, list[ForecastReceipt], dict[str, Any]]] = []
        for round_id, entry in list(self.pending_rounds.items()):
            if round_id in self.settled_rounds:
                continue
            raw_receipts = entry.get("receipts", {})
            if not raw_receipts:
                continue
            ch_d = entry["challenge"]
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
            )
            ch = FireChallenge(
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
            )
            receipts = [ForecastReceipt.from_dict(r) for r in raw_receipts.values()]
            out.append((ch, receipts, entry))
        return out

    def receipts_to_forecasts(self, receipts: list[ForecastReceipt], t1_utc: datetime | str) -> list[MinerForecast]:
        """Convert stored receipts to MinerForecasts, strictly rejecting any receipt timestamped after T1."""
        t1_dt = _parse_utc(t1_utc) if isinstance(t1_utc, str) else t1_utc.astimezone(timezone.utc)
        valid: list[MinerForecast] = []
        for r in receipts:
            rec_key = f"{r.round_id}:{r.uid}"
            if rec_key in self.settled_receipt_keys:
                continue
            rec_dt = _parse_utc(r.received_at_utc)
            dl_dt = _parse_utc(r.deadline_utc)
            if rec_dt > dl_dt or rec_dt >= t1_dt:
                # Reject any post-outcome / post-deadline receipt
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
            if fc.compute_commitment_hash() != r.commitment_hash:
                continue
            valid.append(fc)
        return valid

    def mark_settled(
        self,
        round_id: str,
        settled_uids: list[int],
        summary: dict[str, Any] | None = None,
    ) -> None:
        """Mark a round and all its scored (round_id, uid) pairs as permanently settled (idempotent)."""
        self.settled_rounds[round_id] = summary or {"settled_at_utc": datetime.now(timezone.utc).isoformat()}
        for uid in settled_uids:
            self.settled_receipt_keys.add(f"{round_id}:{int(uid)}")
        self.pending_rounds.pop(round_id, None)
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
