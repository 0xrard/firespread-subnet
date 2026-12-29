import { createClient } from "@supabase/supabase-js";
import type { FireSpreadSnapshot, VerifiedRound } from "./types";

function dedupeVerifiedRounds(rounds: VerifiedRound[]): VerifiedRound[] {
  const byEvent = new Map<string, VerifiedRound>();
  for (const r of rounds) {
    const key = `${r.cluster_id}|${(r.t0_utc || "").slice(0, 16)}`;
    const prev = byEvent.get(key);
    if (!prev) {
      byEvent.set(key, r);
      continue;
    }
    const rIsLive = r.settlement_mode === "pre_committed" || r.round_id.startsWith("LIVE-");
    const prevIsLive = prev.settlement_mode === "pre_committed" || prev.round_id.startsWith("LIVE-");
    if (rIsLive && !prevIsLive) {
      byEvent.set(key, r);
    }
  }
  return Array.from(byEvent.values()).sort((a, b) => (b.t1_utc || "").localeCompare(a.t1_utc || ""));
}

export async function loadFireSpreadData(): Promise<{
  data: FireSpreadSnapshot;
  source: "supabase" | "snapshot";
}> {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
  const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;

  if (url && anonKey) {
    try {
      const supabase = createClient(url, anonKey);
      const [statusRes, lbRes, liveRes, liveRoundsRes] = await Promise.all([
        supabase.from("subnet_status").select("*").eq("id", 1).maybeSingle(),
        supabase.from("miner_leaderboard").select("*").order("normalized_weight", { ascending: false }),
        supabase.from("live_forecasts").select("payload").order("max_frp", { ascending: false }).limit(12),
        supabase
          .from("verified_rounds")
          .select("payload")
          .like("round_id", "LIVE-%")
          .order("t1_utc", { ascending: false })
          .limit(24),
      ]);

      if (statusRes.data && liveRes.data && liveRes.data.length > 0) {
        let rawRounds = (liveRoundsRes.data || []).map(
          (r: { payload: unknown }) => r.payload
        ) as VerifiedRound[];
        // Cold-start fallback if fewer than 6 live pre_committed rounds exist yet
        if (rawRounds.length < 6) {
          const fallbackRes = await supabase
            .from("verified_rounds")
            .select("payload")
            .order("t1_utc", { ascending: false })
            .limit(24);
          rawRounds = [
            ...rawRounds,
            ...((fallbackRes.data || []).map((r: { payload: unknown }) => r.payload) as VerifiedRound[]),
          ];
        }
        const verifiedRounds = dedupeVerifiedRounds(rawRounds).slice(0, 24);
        const validRoundsCount = verifiedRounds.filter((r) => !r.voided).length;
        const voidedRoundsCount = verifiedRounds.filter((r) => r.voided).length;

        const snapshot: FireSpreadSnapshot = {
          generated_at_utc: statusRes.data.updated_at,
          subnet_status: {
            name: "FireSpread",
            phase_1_region: "Australia (NASA FIRMS NOAA-20 + NOAA-21 VIIRS 375m)",
            network: statusRes.data.network,
            netuid: statusRes.data.netuid,
            current_block: statusRes.data.current_block,
            last_weights_tx: statusRes.data.last_weights_tx,
            last_weights_mode: "on_chain_testnet",
            total_detections_7d: statusRes.data.total_detections_7d,
            detections_24h: statusRes.data.detections_24h,
            latest_satellite_utc: statusRes.data.updated_at,
            active_clusters_count: statusRes.data.active_clusters_count,
            verified_rounds_count: validRoundsCount || statusRes.data.verified_rounds_count,
            voided_cloud_rounds: voidedRoundsCount,
          },
          miner_leaderboard: lbRes.data || [],
          live_forecasts: liveRes.data.map((r: { payload: unknown }) => r.payload) as FireSpreadSnapshot["live_forecasts"],
          verified_rounds: verifiedRounds,
        };
        return { data: snapshot, source: "supabase" };
      }
    } catch {
      // Fall through cleanly to bundled live snapshot
    }
  }

  const resp = await fetch("/data/firespread_snapshot.json", { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(`Failed to load FireSpread snapshot (${resp.status})`);
  }
  const data = (await resp.json()) as FireSpreadSnapshot;
  data.verified_rounds = dedupeVerifiedRounds(data.verified_rounds || []);
  return { data, source: "snapshot" };
}

export function degToCompass(deg: number): string {
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  return dirs[Math.floor(((deg + 22.5) % 360) / 45)];
}
