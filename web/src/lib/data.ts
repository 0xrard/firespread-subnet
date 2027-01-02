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
      const [
        statusRes,
        lbRes,
        liveRes,
        liveValidRes,
        liveVoidedRes,
        liveValidCountRes,
        liveVoidedCountRes,
      ] = await Promise.all([
        supabase.from("subnet_status").select("*").eq("id", 1).maybeSingle(),
        supabase.from("miner_leaderboard").select("*").order("normalized_weight", { ascending: false }),
        supabase.from("live_forecasts").select("payload").order("max_frp", { ascending: false }).limit(12),
        supabase
          .from("verified_rounds")
          .select("payload")
          .like("round_id", "LIVE-%")
          .eq("voided", false)
          .order("t1_utc", { ascending: false })
          .limit(24),
        supabase
          .from("verified_rounds")
          .select("payload")
          .like("round_id", "LIVE-%")
          .eq("voided", true)
          .order("t1_utc", { ascending: false })
          .limit(6),
        supabase
          .from("verified_rounds")
          .select("round_id", { count: "exact", head: true })
          .like("round_id", "LIVE-%")
          .eq("voided", false),
        supabase
          .from("verified_rounds")
          .select("round_id", { count: "exact", head: true })
          .like("round_id", "LIVE-%")
          .eq("voided", true),
      ]);

      if (statusRes.data && liveRes.data && liveRes.data.length > 0) {
        let rawValidRounds = (liveValidRes.data || []).map(
          (r: { payload: unknown }) => r.payload
        ) as VerifiedRound[];
        const rawVoidedRounds = (liveVoidedRes.data || []).map(
          (r: { payload: unknown }) => r.payload
        ) as VerifiedRound[];

        // Cold-start fallback if fewer than 6 live pre_committed non-void rounds exist yet
        if (rawValidRounds.length < 6) {
          const fallbackRes = await supabase
            .from("verified_rounds")
            .select("payload")
            .eq("voided", false)
            .order("t1_utc", { ascending: false })
            .limit(24);
          rawValidRounds = [
            ...rawValidRounds,
            ...((fallbackRes.data || []).map((r: { payload: unknown }) => r.payload) as VerifiedRound[]),
          ];
        }

        const dedupedValid = dedupeVerifiedRounds(rawValidRounds).slice(0, 24);
        const dedupedVoided = dedupeVerifiedRounds(rawVoidedRounds).slice(0, 6);
        const verifiedRounds = dedupeVerifiedRounds([...dedupedValid, ...dedupedVoided]);
        const validRoundsCount = Math.max(
          typeof liveValidCountRes.count === "number" ? liveValidCountRes.count : 0,
          dedupedValid.length
        );
        const voidedRoundsCount = Math.max(
          typeof liveVoidedCountRes.count === "number" ? liveVoidedCountRes.count : 0,
          dedupedVoided.length
        );

        const snapshot: FireSpreadSnapshot = {
          generated_at_utc: statusRes.data.updated_at,
          subnet_status: {
            name: "FireSpread",
            phase_1_region: "Australia (NASA FIRMS NOAA-20 + NOAA-21 VIIRS 375m)",
            network: statusRes.data.network,
            netuid: statusRes.data.netuid,
            current_block: statusRes.data.current_block,
            last_weights_tx: statusRes.data.last_weights_tx,
            last_weights_mode: statusRes.data.last_weights_mode || "on_chain_testnet",
            last_weights_block: statusRes.data.last_weights_block ?? null,
            last_weights_success: statusRes.data.last_weights_success ?? null,
            last_weights_error: statusRes.data.last_weights_error ?? null,
            last_weights_fallback: statusRes.data.last_weights_fallback ?? null,
            last_weights_fallback_reason: statusRes.data.last_weights_fallback_reason ?? null,
            last_submitted_weights: statusRes.data.last_submitted_weights ?? null,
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
