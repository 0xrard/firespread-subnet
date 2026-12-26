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
                        "total_detections_7d": meta.get("total_detections_7d", 0),
                        "detections_24h": meta.get("detections_24h", 0),
                        "active_clusters_count": meta.get("active_clusters_count", 0),
                        "verified_rounds_count": meta.get("verified_rounds_count", 0),
                        "updated_at": payload.get("generated_at_utc"),
                    }
                ],
            )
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

        status["synced"] = bool(all_ok)
        return status
