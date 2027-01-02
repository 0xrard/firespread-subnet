"""Persistence layer: Supabase REST sync + local JSON snapshot export for Vercel frontend."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

_SAFE_CLUSTER_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


class FireSpreadStorage:
    def __init__(
        self,
        snapshot_paths: list[Path] | None = None,
        supabase_url: str | None = None,
        supabase_key: str | None = None,
    ) -> None:
        self.snapshot_paths = snapshot_paths or []
        self.supabase_url = (supabase_url or os.getenv("SUPABASE_URL", "")).rstrip("/")
        candidates = [
            supabase_key or "",
            os.getenv("SUPABASE_SERVICE_KEY_BARU", ""),
            os.getenv("SUPABASE_SECRET_KEY", ""),
            os.getenv("SUPABASE_SERVICE_KEY", ""),
        ]
        self.supabase_key = next(
            (c for c in candidates if c and not c.startswith("sb_publishable_")),
            next((c for c in candidates if c), ""),
        )

    def write_snapshot(self, payload: dict[str, Any]) -> list[str]:
        written: list[str] = []
        # Strict allow_nan=False prevents invalid NaN/Infinity tokens from ever reaching snapshot JSON (B-08)
        raw = json.dumps(payload, indent=2, allow_nan=False)
        for p in self.snapshot_paths:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(raw, encoding="utf-8")
            written.append(str(p))
        return written

    def sync_supabase(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Upsert subnet state, live forecasts, verified rounds, and miner scores into Supabase."""
        if not self.supabase_url or not self.supabase_key:
            return {"synced": False, "reason": "SUPABASE_URL or SUPABASE_SERVICE_KEY not set"}

        headers = {
            "apikey": self.supabase_key,
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates",
        }
        if not self.supabase_key.startswith("sb_secret_"):
            headers["Authorization"] = f"Bearer {self.supabase_key}"
        status: dict[str, Any] = {"synced": True, "tables": {}}
        all_ok = True

        try:
            with httpx.Client(timeout=15.0, headers=headers) as client:
                # 1. Subnet status snapshot
                meta = payload.get("subnet_status", {})
                r1 = client.post(
                    f"{self.supabase_url}/rest/v1/subnet_status",
                    json=[
                        {
                            "id": 1,
                            "network": meta.get("network", "test"),
                            "netuid": meta.get("netuid"),
                            "current_block": meta.get("current_block"),
                            "last_weights_tx": meta.get("last_weights_tx"),
                            "last_weights_mode": meta.get("last_weights_mode"),
                            "last_weights_block": meta.get("last_weights_block"),
                            "last_weights_success": meta.get("last_weights_success"),
                            "last_weights_error": meta.get("last_weights_error"),
                            "last_weights_fallback": meta.get("last_weights_fallback"),
                            "last_weights_fallback_reason": meta.get("last_weights_fallback_reason"),
                            "last_submitted_weights": meta.get("last_submitted_weights"),
                            "total_detections_7d": meta.get("total_detections_7d", 0),
                            "detections_24h": meta.get("detections_24h", 0),
                            "active_clusters_count": meta.get("active_clusters_count", 0),
                            "verified_rounds_count": meta.get("verified_rounds_count", 0),
                            "updated_at": payload.get("generated_at_utc"),
                        }
                    ],
                )
                if (not r1.is_success) and ("last_weights_" in r1.text or "last_submitted_weights" in r1.text):
                    # Older schemas may not have the new submission columns yet. Retry the original payload
                    # so live sync keeps working until schema.sql is re-applied.
                    r1 = client.post(
                        f"{self.supabase_url}/rest/v1/subnet_status",
                        json=[
                            {
                                "id": 1,
                                "network": meta.get("network", "test"),
                                "netuid": meta.get("netuid"),
                                "current_block": meta.get("current_block"),
                                "last_weights_tx": meta.get("last_weights_tx"),
                                "total_detections_7d": meta.get("total_detections_7d", 0),
                                "detections_24h": meta.get("detections_24h", 0),
                                "active_clusters_count": meta.get("active_clusters_count", 0),
                                "verified_rounds_count": meta.get("verified_rounds_count", 0),
                                "updated_at": payload.get("generated_at_utc"),
                            }
                        ],
                    )
                    status["tables"]["subnet_status_schema_fallback"] = True
                all_ok = all_ok and r1.is_success
                status["tables"]["subnet_status"] = r1.status_code if r1.is_success else f"{r1.status_code}: {r1.text[:160]}"

                # 2. Miner leaderboard
                miners = payload.get("miner_leaderboard", [])
                if miners:
                    r2 = client.post(
                        f"{self.supabase_url}/rest/v1/miner_leaderboard",
                        json=[
                            {
                                "uid": m["uid"],
                                "hotkey": m["hotkey"],
                                "miner_name": m["miner_name"],
                                "model_family": m["model_family"],
                                "avg_brier": m["avg_brier"],
                                "avg_skill_vs_static": m["avg_skill_vs_static"],
                                "ema_score": m["ema_score"],
                                "normalized_weight": m["normalized_weight"],
                                "rounds_scored": m["rounds_scored"],
                                "updated_at": payload.get("generated_at_utc"),
                            }
                            for m in miners
                        ],
                    )
                    all_ok = all_ok and r2.is_success
                    status["tables"]["miner_leaderboard"] = r2.status_code if r2.is_success else f"{r2.status_code}: {r2.text[:160]}"

                # 3. Live forecasts (upsert active clusters, then safely prune extinguished clusters)
                live_rows = payload.get("live_forecasts", [])
                if live_rows:
                    r3 = client.post(
                        f"{self.supabase_url}/rest/v1/live_forecasts",
                        json=[
                            {
                                "cluster_id": lf["cluster_id"],
                                "region": lf["region"],
                                "center_lat": lf["center_lat"],
                                "center_lon": lf["center_lon"],
                                "t0_utc": lf["t0_utc"],
                                "horizon_hours": lf["horizon_hours"],
                                "active_pixel_count": lf["active_pixel_count"],
                                "max_frp": lf["max_frp"],
                                "risk_level": lf["risk_level"],
                                "advisory_text": lf["advisory_text"],
                                "payload": lf,
                                "updated_at": payload.get("generated_at_utc"),
                            }
                            for lf in live_rows
                        ],
                    )
                    all_ok = all_ok and r3.is_success
                    status["tables"]["live_forecasts"] = r3.status_code if r3.is_success else f"{r3.status_code}: {r3.text[:160]}"
                    if r3.is_success:
                        safe_ids = [
                            str(lf["cluster_id"])
                            for lf in live_rows
                            if _SAFE_CLUSTER_ID_RE.match(str(lf.get("cluster_id", "")))
                        ]
                        if safe_ids and len(safe_ids) == len(live_rows):
                            active_ids = ",".join(f'"{cid}"' for cid in safe_ids)
                            r_del = client.delete(
                                f"{self.supabase_url}/rest/v1/live_forecasts",
                                params={"cluster_id": f"not.in.({active_ids})"},
                            )
                            all_ok = all_ok and r_del.is_success
                            status["tables"]["live_forecasts_prune"] = r_del.status_code if r_del.is_success else f"{r_del.status_code}: {r_del.text[:160]}"
                        else:
                            all_ok = False
                            status["tables"]["live_forecasts_prune"] = "skipped_unsafe_cluster_id"

                # 4. Verified satellite rounds
                settled = payload.get("verified_rounds", [])
                if settled:
                    r4 = client.post(
                        f"{self.supabase_url}/rest/v1/verified_rounds",
                        json=[
                            {
                                "round_id": sr["round_id"],
                                "cluster_id": sr["cluster_id"],
                                "region": sr["region"],
                                "center_lat": sr["center_lat"],
                                "center_lon": sr["center_lon"],
                                "t0_utc": sr["t0_utc"],
                                "t1_utc": sr["t1_utc"],
                                "horizon_hours": sr["horizon_hours"],
                                "voided": sr["voided"],
                                "cloud_cover_pct": sr["cloud_cover_pct"],
                                "consensus_brier": sr["consensus_brier"],
                                "static_baseline_brier": sr["static_baseline_brier"],
                                "consensus_skill_vs_static": sr["consensus_skill_vs_static"],
                                "commit_block": sr.get("commit_block"),
                                "settle_block": sr.get("settle_block"),
                                "payload": sr,
                            }
                            for sr in settled
                        ],
                    )
                    all_ok = all_ok and r4.is_success
                    status["tables"]["verified_rounds"] = r4.status_code if r4.is_success else f"{r4.status_code}: {r4.text[:160]}"
        except Exception as exc:
            status["synced"] = False
            status["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            return status

        status["synced"] = bool(all_ok)
        return status

    @staticmethod
    def _parse_utc_epoch(ts: str | None) -> float | None:
        """Parse an ISO-8601 UTC timestamp (handling Z and +00:00) into POSIX seconds."""
        if not ts:
            return None
        from datetime import datetime, timezone

        try:
            dt = datetime.fromisoformat(str(ts).strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).timestamp()
        except ValueError:
            return None

    def verify_supabase_sync(
        self,
        payload: dict[str, Any],
        read_key: str | None = None,
    ) -> dict[str, Any]:
        """Post-sync read-back check proving Supabase actually persisted the latest cycle.

        Uses a public anon key when supplied (`read_key` or `SUPABASE_ANON_KEY` /
        `NEXT_PUBLIC_SUPABASE_ANON_KEY`) to verify public RLS readability, falling back to
        `self.supabase_key` when only the service key is configured.
        """
        if not self.supabase_url:
            return {"verified": False, "errors": ["SUPABASE_URL not set"]}

        public_key = (
            read_key
            or os.getenv("SUPABASE_ANON_KEY", "")
            or os.getenv("NEXT_PUBLIC_SUPABASE_ANON_KEY", "")
        ).strip()
        key = public_key or self.supabase_key
        auth_mode = "public_anon" if public_key else "service_key"
        if not key:
            return {"verified": False, "errors": ["No Supabase read key available"]}

        headers = {"apikey": key}
        if not key.startswith("sb_secret_") and not key.startswith("sb_publishable_"):
            headers["Authorization"] = f"Bearer {key}"

        expected_ts = str(payload.get("generated_at_utc") or "")
        expected_epoch = self._parse_utc_epoch(expected_ts)
        expected_live = len(payload.get("live_forecasts", []))
        expected_miners = len(payload.get("miner_leaderboard", []))
        errors: list[str] = []
        status_updated_at: str | None = None
        timestamp_match = False
        live_rows_count = 0
        leaderboard_rows_count = 0

        try:
            with httpx.Client(timeout=15.0, headers=headers) as client:
                r_st = client.get(
                    f"{self.supabase_url}/rest/v1/subnet_status",
                    params={
                        "id": "eq.1",
                        "select": "updated_at,active_clusters_count,verified_rounds_count,detections_24h",
                    },
                )
                if not r_st.is_success:
                    errors.append(f"subnet_status read HTTP {r_st.status_code}")
                else:
                    rows = r_st.json()
                    if not isinstance(rows, list) or not rows:
                        errors.append("subnet_status row id=1 missing on read-back")
                    else:
                        status_updated_at = str(rows[0].get("updated_at") or "")
                        got_epoch = self._parse_utc_epoch(status_updated_at)
                        if expected_epoch is not None and got_epoch is not None:
                            timestamp_match = abs(got_epoch - expected_epoch) <= 2.0
                        else:
                            timestamp_match = bool(expected_ts and status_updated_at == expected_ts)
                        if not timestamp_match:
                            errors.append(
                                f"subnet_status.updated_at mismatch (got={status_updated_at!r}, expected={expected_ts!r})"
                            )

                r_live = client.get(
                    f"{self.supabase_url}/rest/v1/live_forecasts",
                    params={"select": "cluster_id"},
                )
                if not r_live.is_success:
                    errors.append(f"live_forecasts read HTTP {r_live.status_code}")
                else:
                    lrows = r_live.json()
                    live_rows_count = len(lrows) if isinstance(lrows, list) else 0
                    if expected_live > 0 and live_rows_count != expected_live:
                        errors.append(
                            f"live_forecasts count mismatch (got={live_rows_count}, expected={expected_live})"
                        )

                r_lb = client.get(
                    f"{self.supabase_url}/rest/v1/miner_leaderboard",
                    params={"select": "uid"},
                )
                if not r_lb.is_success:
                    errors.append(f"miner_leaderboard read HTTP {r_lb.status_code}")
                else:
                    lb_rows = r_lb.json()
                    leaderboard_rows_count = len(lb_rows) if isinstance(lb_rows, list) else 0
                    if expected_miners > 0 and leaderboard_rows_count < expected_miners:
                        errors.append(
                            f"miner_leaderboard count too low (got={leaderboard_rows_count}, expected>={expected_miners})"
                        )
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {str(exc)[:180]}")

        return {
            "verified": len(errors) == 0,
            "auth_mode": auth_mode,
            "status_updated_at": status_updated_at,
            "expected_updated_at": expected_ts,
            "timestamp_match": timestamp_match,
            "live_forecasts_rows": live_rows_count,
            "expected_live_forecasts": expected_live,
            "leaderboard_rows": leaderboard_rows_count,
            "errors": errors,
        }

    def _service_headers(self, prefer_upsert: bool = False) -> dict[str, str]:
        headers = {
            "apikey": self.supabase_key,
            "Content-Type": "application/json",
        }
        if prefer_upsert:
            headers["Prefer"] = "resolution=merge-duplicates"
        if not self.supabase_key.startswith("sb_secret_"):
            headers["Authorization"] = f"Bearer {self.supabase_key}"
        return headers

    def restore_validator_state(
        self,
        state_path: Path | str,
        epoch: str = "v3",
        overwrite_existing: bool = False,
    ) -> dict[str, Any]:
        """Restore `validator_state.json` from private Supabase `validator_state` table on cache miss.

        Never overwrites an existing valid local state file unless `overwrite_existing=True`.
        Callers that need fail-closed recovery should use `firespread.runtime.prepare_validator_state`.
        """
        target = Path(state_path)
        if target.exists() and not overwrite_existing:
            return {"restored": False, "reason": "local_state_exists", "epoch": epoch}
        if not self.supabase_url or not self.supabase_key:
            return {"restored": False, "reason": "supabase_not_configured", "epoch": epoch}
        if not _SAFE_CLUSTER_ID_RE.match(str(epoch)):
            return {"restored": False, "reason": "invalid_epoch", "epoch": epoch}

        try:
            with httpx.Client(timeout=15.0, headers=self._service_headers()) as client:
                r = client.get(
                    f"{self.supabase_url}/rest/v1/validator_state",
                    params={"epoch": f"eq.{epoch}", "select": "state,updated_at"},
                )
            if r.status_code == 404 or "PGRST205" in r.text:
                return {"restored": False, "reason": "table_not_created_run_schema_sql", "epoch": epoch}
            if not r.is_success:
                return {"restored": False, "reason": f"http_{r.status_code}", "epoch": epoch}
            rows = r.json()
            if not isinstance(rows, list) or not rows:
                return {"restored": False, "reason": "no_remote_backup_for_epoch", "epoch": epoch}
            state_obj = rows[0].get("state")
            if not isinstance(state_obj, dict):
                return {"restored": False, "reason": "invalid_remote_state_payload", "epoch": epoch}
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_text(json.dumps(state_obj, indent=2, allow_nan=False), encoding="utf-8")
            os.replace(tmp, target)
            return {
                "restored": True,
                "epoch": epoch,
                "updated_at": rows[0].get("updated_at"),
            }
        except Exception as exc:
            return {"restored": False, "reason": f"{type(exc).__name__}: {str(exc)[:140]}", "epoch": epoch}

    def backup_validator_state(
        self,
        state_path: Path | str,
        epoch: str = "v3",
        updated_at_utc: str | None = None,
    ) -> dict[str, Any]:
        """Back up local `validator_state.json` to private Supabase `validator_state` table (service_role only).

        Degrades gracefully if the table has not been provisioned yet so CI sync never breaks.
        """
        src = Path(state_path)
        if not src.exists():
            return {"backed_up": False, "reason": "local_state_missing", "epoch": epoch}
        if not self.supabase_url or not self.supabase_key:
            return {"backed_up": False, "reason": "supabase_not_configured", "epoch": epoch}
        if not _SAFE_CLUSTER_ID_RE.match(str(epoch)):
            return {"backed_up": False, "reason": "invalid_epoch", "epoch": epoch}

        try:
            state_obj = json.loads(src.read_text(encoding="utf-8"))
            if not isinstance(state_obj, dict):
                return {"backed_up": False, "reason": "invalid_local_state_json", "epoch": epoch}
            row: dict[str, Any] = {"epoch": epoch, "state": state_obj}
            if updated_at_utc:
                row["updated_at"] = updated_at_utc
            with httpx.Client(timeout=15.0, headers=self._service_headers(prefer_upsert=True)) as client:
                r = client.post(f"{self.supabase_url}/rest/v1/validator_state", json=[row])
            if r.status_code == 404 or "PGRST205" in r.text:
                return {"backed_up": False, "reason": "table_not_created_run_schema_sql", "epoch": epoch}
            if not r.is_success:
                return {"backed_up": False, "reason": f"http_{r.status_code}: {r.text[:140]}", "epoch": epoch}
            return {"backed_up": True, "status": r.status_code, "epoch": epoch}
        except Exception as exc:
            return {"backed_up": False, "reason": f"{type(exc).__name__}: {str(exc)[:140]}", "epoch": epoch}


