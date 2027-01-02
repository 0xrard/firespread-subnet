"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowLeft,
  ChevronDown,
  ChevronUp,
  CloudRain,
  Compass,
  Droplets,
  ExternalLink,
  Flame,
  RefreshCw,
  ShieldCheck,
  Thermometer,
  Wind,
} from "lucide-react";
import FireMap, { googleMapsSatelliteUrl } from "./FireMap";
import { degToCompass, loadFireSpreadData } from "@/lib/data";
import type { FireSpreadSnapshot, LiveForecast, MinerLeaderboardRow, VerifiedRound } from "@/lib/types";

function riskHeadline(level: LiveForecast["risk_level"]): {
  title: string;
  subtitle: string;
  dot: string;
  badge: string;
} {
  if (level === "EXTREME") {
    return {
      title: "Severe fire",
      subtitle: "High spread risk · strong wind or intense heat",
      dot: "bg-red-500",
      badge: "bg-red-500/15 text-red-300",
    };
  }
  if (level === "HIGH") {
    return {
      title: "Active fire",
      subtitle: "Moderate-high spread risk · moving with wind",
      dot: "bg-orange-400",
      badge: "bg-orange-500/15 text-orange-300",
    };
  }
  return {
    title: "Localized fire",
    subtitle: "Slow localized drift · lower immediate risk",
    dot: "bg-amber-300",
    badge: "bg-amber-400/15 text-amber-200",
  };
}

function modelPlainCaption(
  selectedUid: number | "consensus",
  live: LiveForecast | null,
  leaderboard?: MinerLeaderboardRow[]
): string {
  if (selectedUid === "consensus" || !live) {
    return "Combined forecast from the top verified AI models (lazy & gaming models are automatically removed).";
  }
  const mf = live.miner_forecasts.find((m) => m.uid === selectedUid);
  if (!mf) return "";
  const lower = mf.miner_name.toLowerCase();
  const lbRow = leaderboard?.find((r) => r.uid === mf.uid);
  const roundsScored = Number(lbRow?.rounds_scored ?? 0);
  const inProbation = lbRow !== undefined && roundsScored < 4;
  const wtLabel =
    mf.weight === 0
      ? lower.includes("lazy") && !inProbation
        ? "0% weight — auto-eliminated"
        : inProbation
        ? `0% weight — probation (${roundsScored}/4 passes)`
        : "0% weight — below +1% pooled gate"
      : `${Math.round(mf.weight * 100)}% weight`;
  const isSealed = Boolean(mf.prob_grid_sealed) || !mf.prob_grid || mf.prob_grid.length === 0;
  const sealedNote = isSealed
    ? " Individual grid sealed until commit window closes (anti-copy); map shows consensus."
    : "";
  if (lower.includes("lazy")) {
    return `${mf.miner_name} (${wtLabel}): assumes fire won't move, so spread zones vanish.${sealedNote}`;
  }
  if (lower.includes("ember")) {
    return `${mf.miner_name} (${wtLabel}): ML model trained on prior Australian NASA passes.${sealedNote}`;
  }
  if (lower.includes("rothermel")) {
    return `${mf.miner_name} (${wtLabel}): physics model pushing spread along wind & uphill slopes.${sealedNote}`;
  }
  if (lower.includes("isotropic")) {
    return `${mf.miner_name} (${wtLabel}): spreads evenly in all directions, ignoring wind.${sealedNote}`;
  }
  return `${mf.miner_name} (${wtLabel}): competing fire spread model.${sealedNote}`;
}

function shortModelChipName(name: string, weight: number): string {
  const lower = name.toLowerCase();
  const suffix = weight === 0 ? " (0%)" : "";
  if (lower.includes("lazy")) return `Lazy${suffix}`;
  if (lower.includes("ember")) return `EmberML${suffix}`;
  if (lower.includes("rothermel")) return `Wind Physics${suffix}`;
  if (lower.includes("isotropic")) return `Radial${suffix}`;
  return `${name.split("-")[0]}${suffix}`;
}

function formatSkillDelta(skill: number): { isBaseline: boolean; positive: boolean; text: string } {
  if (Math.abs(skill) < 0.0005) {
    return { isBaseline: true, positive: false, text: "Baseline" };
  }
  const pct = skill * 100;
  const positive = pct > 0;
  const mag = Math.abs(pct) < 1 ? Math.abs(pct).toFixed(1) : Math.round(Math.abs(pct)).toString();
  return {
    isBaseline: false,
    positive,
    text: `${positive ? "+" : "-"}${mag}%`,
  };
}

function formatUpdatedAgo(iso: string): string {
  const diffMin = Math.max(1, Math.round((Date.now() - new Date(iso).getTime()) / 60000));
  if (diffMin < 60) return `Updated ${diffMin}m ago`;
  const hrs = Math.round(diffMin / 60);
  if (hrs < 24) return `Updated ${hrs}h ago`;
  return `Updated ${Math.round(hrs / 24)}d ago`;
}

function formatNextPassCountdown(nextPassIso: string, lastPassIso: string): string {
  const nowMs = Date.now();
  let targetMs = new Date(nextPassIso).getTime();
  const baseMs = new Date(lastPassIso).getTime();
  const orbitStepMs = 6 * 60 * 60 * 1000; // NOAA-20 + NOAA-21 VIIRS dual-satellite ~6h cycle
  if (!Number.isFinite(targetMs) && Number.isFinite(baseMs)) {
    targetMs = baseMs + orbitStepMs;
  }
  while (Number.isFinite(targetMs) && targetMs <= nowMs) {
    targetMs += orbitStepMs;
  }
  const remMin = Math.max(1, Math.round((targetMs - nowMs) / 60000));
  if (remMin < 60) return `Next NASA pass ~${remMin}m`;
  const h = Math.floor(remMin / 60);
  const m = remMin % 60;
  return m >= 10 ? `Next NASA pass ~${h}h ${m}m` : `Next NASA pass ~${h}h`;
}

function estimateAreaStats(
  t0Grid: number[][],
  probGrid: number[][] | null
): { activeKm2: number; riskKm2: number; riskAcres: number } {
  let activeKm2 = 0;
  for (const row of t0Grid) {
    for (const v of row) {
      if (v >= 0.5) activeKm2 += 1;
    }
  }
  activeKm2 = Math.max(1, activeKm2);

  let riskKm2 = 0;
  const grid = probGrid || t0Grid;
  for (const row of grid) {
    for (const v of row) {
      if (v >= 0.08) riskKm2 += 1;
    }
  }
  riskKm2 = Math.max(activeKm2, riskKm2);
  const riskAcres = Math.round((riskKm2 * 247.105) / 50) * 50;
  return { activeKm2, riskKm2, riskAcres };
}

export default function FireSpreadDashboard() {
  const [snapshot, setSnapshot] = useState<FireSpreadSnapshot | null>(null);
  const [dataSource, setDataSource] = useState<"supabase" | "snapshot">("snapshot");
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [mainTab, setMainTab] = useState<"map" | "engine">("map");
  const [mapMode, setMapMode] = useState<"live" | "audit">("live");
  const [visualStyle, setVisualStyle] = useState<"smooth" | "grid">("smooth");
  const [selectedLive, setSelectedLive] = useState<LiveForecast | null>(null);
  const [selectedAudit, setSelectedAudit] = useState<VerifiedRound | null>(null);
  const [selectedMinerUid, setSelectedMinerUid] = useState<number | "consensus">("consensus");
  const [auditReveal, setAuditReveal] = useState<number>(85);
  const [show24hWeather, setShow24hWeather] = useState(false);
  const [showFireList, setShowFireList] = useState(false);
  const [showChainDetails, setShowChainDetails] = useState(false);
  const [checksPage, setChecksPage] = useState(1);
  const [checksSort, setChecksSort] = useState<"newest" | "best" | "lowest">("newest");
  const [fireSheetOpen, setFireSheetOpen] = useState(false);
  const [focusTrigger, setFocusTrigger] = useState(0);
  const [sheetDragY, setSheetDragY] = useState(0);
  const dragStartYRef = useRef<number | null>(null);
  const sheetScrollRef = useRef<HTMLDivElement | null>(null);

  const handleOpenLiveFire = useCallback((lf: LiveForecast, fromList = false) => {
    setSelectedLive(lf);
    setShow24hWeather(false);
    setSheetDragY(0);
    setFireSheetOpen(true);
    setFocusTrigger((n) => n + 1);
    if (fromList && typeof window !== "undefined" && window.innerWidth < 1024) {
      setShowFireList(false);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }, []);

  const handleOpenAuditFire = useCallback((vr: VerifiedRound, fromList = false) => {
    setSelectedAudit(vr);
    setSheetDragY(0);
    setFireSheetOpen(true);
    setFocusTrigger((n) => n + 1);
    if (fromList && typeof window !== "undefined" && window.innerWidth < 1024) {
      setShowFireList(false);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }, []);

  const handleCloseSheet = useCallback(() => {
    setFireSheetOpen(false);
    setSheetDragY(0);
    setShow24hWeather(false);
  }, []);

  // On Mobile (< 1024px), panning/clicking the map dismisses the floating bottom sheet;
  // on Desktop (>= 1024px), the detail inspector is cleanly docked in the right sidebar so map exploration stays uninterrupted.
  const handleMapDismissSheet = useCallback(() => {
    if (typeof window !== "undefined" && window.innerWidth < 1024) {
      handleCloseSheet();
    }
  }, [handleCloseSheet]);

  const handleSheetTouchStart = (e: React.TouchEvent) => {
    if ((sheetScrollRef.current?.scrollTop ?? 0) > 2) {
      dragStartYRef.current = null;
      return;
    }
    dragStartYRef.current = e.touches[0].clientY;
  };

  const handleSheetTouchMove = (e: React.TouchEvent) => {
    if (dragStartYRef.current === null) return;
    const dy = e.touches[0].clientY - dragStartYRef.current;
    if (dy > 0) {
      setSheetDragY(dy);
    } else {
      setSheetDragY(0);
    }
  };

  const handleSheetTouchEnd = () => {
    if (sheetDragY > 55) {
      handleCloseSheet();
    } else {
      setSheetDragY(0);
    }
    dragStartYRef.current = null;
  };

  const fetchLatest = useCallback(async (isInitial = false) => {
    if (!isInitial) setRefreshing(true);
    try {
      const { data, source } = await loadFireSpreadData();
      setSnapshot(data);
      setDataSource(source);
      setError(null);
      setSelectedLive((prev) => {
        if (!data.live_forecasts.length) return null;
        if (prev) {
          const match = data.live_forecasts.find((f) => f.cluster_id === prev.cluster_id);
          if (match) return match;
        }
        return data.live_forecasts[0];
      });
      setSelectedAudit((prev) => {
        const valid = data.verified_rounds.filter((r) => !r.voided);
        if (!valid.length) return null;
        if (prev) {
          const match = valid.find((r) => r.round_id === prev.round_id);
          if (match) return match;
        }
        return valid[0];
      });
    } catch (err) {
      if (isInitial) {
        setError(err instanceof Error ? err.message : "Failed to load data");
      }
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    if (typeof window !== "undefined" && window.innerWidth >= 1024) {
      setShowFireList(true);
    }
    fetchLatest(true);
    const timer = setInterval(() => {
      fetchLatest(false);
    }, 5 * 60 * 1000);
    return () => clearInterval(timer);
  }, [fetchLatest]);

  useEffect(() => {
    if (!fireSheetOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") handleCloseSheet();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [fireSheetOpen, handleCloseSheet]);

  const activeProbGrid = useMemo(() => {
    if (mapMode === "audit") {
      return selectedAudit?.consensus_prob_grid ?? null;
    }
    if (!selectedLive) return null;
    if (selectedMinerUid === "consensus") {
      return selectedLive.consensus_prob_grid;
    }
    const found = selectedLive.miner_forecasts.find((m) => m.uid === selectedMinerUid);
    return found && found.prob_grid && found.prob_grid.length > 0
      ? found.prob_grid
      : selectedLive.consensus_prob_grid;
  }, [mapMode, selectedLive, selectedAudit, selectedMinerUid]);

  if (error) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#090b10] p-4 text-zinc-200">
        <div className="w-full max-w-md rounded-2xl border border-red-500/30 bg-red-950/20 p-6 text-center">
          <Flame className="mx-auto mb-3 h-8 w-8 text-red-400" />
          <h2 className="text-base font-semibold text-white">Unable to load FireSpread data</h2>
          <p className="mt-2 text-xs leading-relaxed text-zinc-400">{error}</p>
          <button
            type="button"
            onClick={() => {
              setError(null);
              fetchLatest(true);
            }}
            className="mt-4 inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-full bg-white px-5 py-2.5 text-xs font-semibold text-zinc-950 transition hover:bg-zinc-200 active:scale-[0.98] sm:w-auto cursor-pointer"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Try again
          </button>
        </div>
      </div>
    );
  }

  if (!snapshot) {
    return (
      <div className="flex min-h-screen flex-col bg-[#090b10] text-zinc-300">
        <header className="border-b border-white/8 bg-[#090b10]/92 px-3 py-2.5 sm:px-5">
          <div className="mx-auto flex max-w-[1520px] items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <div className="h-8 w-8 animate-pulse rounded-full bg-zinc-800/80" />
              <div className="h-4 w-24 animate-pulse rounded bg-zinc-800/80" />
            </div>
            <div className="h-9 w-44 animate-pulse rounded-full bg-zinc-900" />
            <div className="h-9 w-9 animate-pulse rounded-full bg-zinc-900" />
          </div>
        </header>
        <div className="mx-auto grid w-full max-w-[1520px] flex-1 grid-cols-1 gap-3 p-3 sm:p-5 lg:grid-cols-12 lg:gap-5">
          <div className="flex flex-col gap-3 lg:col-span-8">
            <div className="h-[clamp(350px,46svh,440px)] w-full animate-pulse rounded-2xl border border-white/10 bg-[#10141d] sm:h-[520px] lg:h-[540px]" />
            <div className="h-32 w-full animate-pulse rounded-2xl border border-white/10 bg-[#10141d]" />
          </div>
          <div className="h-20 w-full animate-pulse rounded-2xl border border-white/10 bg-[#10141d] lg:col-span-4 lg:h-[540px]" />
        </div>
      </div>
    );
  }

  const st = snapshot.subnet_status;
  const nonVoidRounds = snapshot.verified_rounds.filter((r) => !r.voided);

  const handleInspectAuditOnMap = (round: VerifiedRound) => {
    setSelectedAudit(round);
    setMapMode("audit");
    setAuditReveal(100);
    setFocusTrigger((n) => n + 1);
    setMainTab("map");
  };

  const liveRisk = selectedLive ? riskHeadline(selectedLive.risk_level) : null;
  const hasFireDetail =
    (mapMode === "live" && Boolean(selectedLive && liveRisk)) ||
    (mapMode === "audit" && Boolean(selectedAudit));

  const fireDetailContent =
    mapMode === "live" && selectedLive && liveRisk ? (
      <div>
        {/* Header matching Google Maps Wildfire Sheet */}
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-red-600 text-white shadow-sm">
            <Flame className="h-5 w-5" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h3 className="text-lg font-bold tracking-tight text-white">{liveRisk.title}</h3>
              <span className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${liveRisk.badge}`}>
                {selectedLive.risk_level}
              </span>
            </div>
            <p className="text-xs text-zinc-300">{liveRisk.subtitle}</p>
          </div>
        </div>

        {/* Google-Maps-style compact status strip */}
        <div className="mt-3 flex items-center gap-3 rounded-xl bg-white/5 px-3 py-2 text-xs text-zinc-200">
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full border border-yellow-300 bg-red-500/85" />
            Active now
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full border border-dashed border-amber-400 bg-orange-600/50" />
            Next 12h spread
          </span>
        </div>

        {/* Location, Satellite Source & Estimated Area */}
        <div className="mt-3">
          <div className="text-sm font-semibold text-white">
            {selectedLive.location_name || selectedLive.region}
          </div>
          <div className="text-xs text-zinc-400 tabular-nums">
            From NASA VIIRS satellites · {selectedLive.active_pixel_count} hotspots detected
          </div>
          {(() => {
            const area = estimateAreaStats(selectedLive.fire_grid_t0, activeProbGrid);
            return (
              <div className="mt-1.5 text-xs font-medium text-zinc-200 tabular-nums">
                Active front ~{area.activeKm2} km² ·{" "}
                <span className="text-orange-300">
                  12h spread risk ~{area.riskKm2} km² (~{area.riskAcres.toLocaleString("en-US")} acres)
                </span>
              </div>
            );
          })()}
        </div>

        {/* Clean 3-Stat Plain Strip */}
        <div className="mt-3.5 grid grid-cols-3 divide-x divide-white/8 border-y border-white/8 py-2.5 text-center tabular-nums">
          <div>
            <div className="flex items-center justify-center gap-1 text-[11px] text-zinc-400">
              <Wind className="h-3 w-3 text-sky-400" /> Wind
            </div>
            <div className="mt-0.5 text-sm font-semibold text-white">
              {degToCompass(selectedLive.weather.wind_to_deg)}{" "}
              {selectedLive.weather.wind_speed_kmh.toFixed(0)} km/h
            </div>
          </div>
          <div>
            <div className="flex items-center justify-center gap-1 text-[11px] text-zinc-400">
              <Thermometer className="h-3 w-3 text-orange-400" /> Temp
            </div>
            <div className="mt-0.5 text-sm font-semibold text-white">
              {selectedLive.weather.temp_c.toFixed(0)}°C
            </div>
          </div>
          <div>
            <div className="flex items-center justify-center gap-1 text-[11px] text-zinc-400">
              <Droplets className="h-3 w-3 text-sky-300" /> Rain 24h
            </div>
            <div className="mt-0.5 text-sm font-semibold text-white">
              {selectedLive.weather_outlook
                ? `${selectedLive.weather_outlook.rain_total_24h_mm.toFixed(1)} mm`
                : `${selectedLive.weather.precip_mm.toFixed(1)} mm`}
            </div>
          </div>
        </div>

        {/* Collapsible 24h Weather Outlook */}
        {selectedLive.weather_outlook && (
          <div className="mt-3">
            <button
              type="button"
              onClick={() => setShow24hWeather((v) => !v)}
              className="flex min-h-[44px] w-full items-center justify-between gap-2 rounded-xl bg-zinc-900/90 px-3 py-2.5 text-left text-xs transition hover:bg-zinc-800 active:bg-zinc-800 sm:min-h-0 sm:py-2 cursor-pointer"
            >
              <div className="flex items-center gap-2 text-zinc-200">
                <CloudRain className="h-4 w-4 shrink-0 text-sky-400" />
                <span>
                  {selectedLive.weather_outlook.rain_total_24h_mm >= 1.0
                    ? `Rain expected (${selectedLive.weather_outlook.rain_total_24h_mm.toFixed(1)} mm)`
                    : "Dry next 24h (0 mm rain)"}
                  {selectedLive.weather_outlook.wind_shift_alert.detected &&
                    ` · Wind shifts to ${selectedLive.weather_outlook.wind_shift_alert.to_compass} in ~${selectedLive.weather_outlook.wind_shift_alert.at_hour}h`}
                </span>
              </div>
              {show24hWeather ? (
                <ChevronUp className="h-4 w-4 shrink-0 text-zinc-400" />
              ) : (
                <ChevronDown className="h-4 w-4 shrink-0 text-zinc-400" />
              )}
            </button>

            {show24hWeather && selectedLive.weather_outlook.steps.length > 0 && (
              <div className="mt-2.5 space-y-2">
                <p className="text-xs leading-relaxed text-zinc-300">
                  {selectedLive.weather_outlook.rain_relief_text}{" "}
                  {selectedLive.weather_outlook.wind_shift_alert.summary}.
                </p>
                <div className="grid grid-cols-4 gap-1.5 tabular-nums">
                  {selectedLive.weather_outlook.steps.map((step) => {
                    const hasRain = step.precip_3h_mm >= 0.2;
                    return (
                      <div
                        key={step.offset_h}
                        className={`rounded-lg px-1.5 py-2 text-center ${
                          hasRain ? "bg-sky-950/60 ring-1 ring-sky-500/30" : "bg-zinc-900/70"
                        }`}
                      >
                        <div className="text-[11px] text-zinc-400">
                          {step.offset_h === 0 ? "Now" : `+${step.offset_h}h`}
                        </div>
                        <div className="mt-0.5 text-xs font-semibold text-white">
                          {step.temp_c.toFixed(0)}°
                        </div>
                        <div
                          className={`text-[11px] ${
                            hasRain ? "font-semibold text-sky-300" : "text-zinc-400"
                          }`}
                        >
                          {hasRain ? `${step.precip_3h_mm.toFixed(1)}mm` : "Dry"}
                        </div>
                        <div className="text-[11px] text-zinc-400">
                          {degToCompass(step.wind_to_deg)} {step.wind_speed_kmh.toFixed(0)}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Native Google-Maps-Style Action Pill */}
        <div className="mt-3.5 border-t border-white/8 pt-3.5">
          <a
            href={googleMapsSatelliteUrl(
              selectedLive.hotspot_lat ?? selectedLive.center_lat,
              selectedLive.hotspot_lon ?? selectedLive.center_lon
            )}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-full bg-white px-4 py-2.5 text-xs font-semibold text-zinc-950 transition hover:bg-zinc-200 active:scale-[0.98] sm:min-h-0 sm:w-auto sm:py-2"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            Open in Google Maps
          </a>

          <p className="mt-3 text-xs leading-relaxed text-zinc-400">
            Experimental AI forecast (1 km grid) — not an official emergency alert. Always follow local fire authority evacuation orders.
          </p>
        </div>
      </div>
    ) : selectedAudit ? (
      <div>
        {/* Verified NASA Proof Sheet */}
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-emerald-500/20 text-emerald-300">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-base font-bold text-white">Verified by NASA</h3>
              {(() => {
                const badge = formatSkillDelta(selectedAudit.consensus_skill_vs_static);
                return (
                  <span
                    className={`rounded-full px-2 py-0.5 text-[11px] font-semibold tabular-nums ${
                      badge.isBaseline
                        ? "bg-zinc-800/90 text-zinc-300"
                        : badge.positive
                        ? "bg-emerald-500/15 text-emerald-300"
                        : "bg-amber-500/15 text-amber-300"
                    }`}
                  >
                    {badge.isBaseline ? "Baseline" : `${badge.text} skill`}
                  </span>
                );
              })()}
            </div>
            <p className="text-xs text-zinc-300">
              Checked {selectedAudit.horizon_hours.toFixed(0)}h later against real satellite overpass
            </p>
          </div>
        </div>

        <div className="mt-3">
          <div className="text-sm font-semibold text-white">
            {selectedAudit.location_name || selectedAudit.region}
          </div>
          <div className="mt-0.5 text-xs text-zinc-400 tabular-nums">
            Wind {degToCompass(selectedAudit.weather.wind_to_deg)}{" "}
            {selectedAudit.weather.wind_speed_kmh.toFixed(0)} km/h ·{" "}
            {selectedAudit.weather.temp_c.toFixed(0)}°C
          </div>
        </div>

        <div className="mt-3.5 border-t border-white/8 pt-3.5">
          <a
            href={googleMapsSatelliteUrl(selectedAudit.center_lat, selectedAudit.center_lon)}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-full bg-white px-4 py-2.5 text-xs font-semibold text-zinc-950 transition hover:bg-zinc-200 active:scale-[0.98] sm:min-h-0 sm:w-auto sm:py-2"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            Open in Google Maps
          </a>
        </div>
      </div>
    ) : null;

  return (
    <div className="flex min-h-screen flex-col bg-[#090b10] text-zinc-100">
      {/* Minimal Single-Row Header */}
      <header className="sticky top-0 z-30 border-b border-white/8 bg-[#090b10]/92 backdrop-blur-xl">
        <div className="mx-auto flex max-w-[1520px] items-center justify-between gap-2 px-3 py-2 sm:px-5 sm:py-2.5">
          {/* Brand */}
          <div className="flex shrink-0 items-center gap-2 sm:gap-2.5">
            <img
              src="/logo.png"
              alt="FireSpread"
              className="h-8 w-8 shrink-0 object-contain sm:h-9 sm:w-9"
            />
            <div className="leading-tight">
              <h1 className="whitespace-nowrap text-sm font-bold tracking-tight text-white sm:text-base lg:text-lg">
                FireSpread
              </h1>
              <span className="hidden text-xs text-zinc-400 sm:inline">
                Australia · NASA Satellite Fire Forecast
              </span>
            </div>
          </div>

          {/* 2 Simple Human Tabs */}
          <nav className="flex shrink-0 items-center rounded-full border border-white/10 bg-zinc-900/90 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setMainTab("map")}
              className={`flex min-h-[36px] items-center gap-1.5 whitespace-nowrap rounded-full px-3 py-1.5 font-medium transition active:scale-[0.97] sm:min-h-0 sm:px-3.5 cursor-pointer ${
                mainTab === "map" ? "bg-white text-zinc-950" : "text-zinc-300 hover:text-white"
              }`}
            >
              <Compass className="h-3.5 w-3.5 shrink-0" />
              Fire Map
            </button>
            <button
              type="button"
              onClick={() => setMainTab("engine")}
              className={`flex min-h-[36px] items-center gap-1.5 whitespace-nowrap rounded-full px-3 py-1.5 font-medium transition active:scale-[0.97] sm:min-h-0 sm:px-3.5 cursor-pointer ${
                mainTab === "engine" ? "bg-white text-zinc-950" : "text-zinc-300 hover:text-white"
              }`}
            >
              <Activity className="h-3.5 w-3.5 shrink-0" />
              AI Network
            </button>
          </nav>

          {/* Compact Live NetUID Pill */}
          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              onClick={() => setMainTab("engine")}
              className="hidden items-center gap-1.5 whitespace-nowrap rounded-full border border-emerald-500/25 bg-emerald-950/35 px-3 py-1.5 text-xs font-medium text-emerald-300 transition hover:bg-emerald-950/65 sm:flex cursor-pointer tabular-nums"
              title="Inspect Bittensor Testnet NetUID 781 metrics"
            >
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              NetUID #{st.netuid ?? 781}
            </button>
            <button
              type="button"
              onClick={() => fetchLatest(false)}
              disabled={refreshing}
              title="Refresh latest NASA satellite & weather data"
              className="flex h-9 w-9 items-center justify-center rounded-full border border-white/10 bg-zinc-900/80 text-zinc-300 transition hover:border-white/20 hover:text-white active:scale-[0.95] disabled:opacity-40 sm:h-8 sm:w-8 cursor-pointer"
              aria-label="Refresh"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>
      </header>

      {/* TAB 1: Citizen-First Clean Fire Map */}
      {mainTab === "map" ? (
        <main className="mx-auto grid w-full max-w-[1520px] flex-1 grid-cols-1 gap-3 p-3 sm:gap-4 sm:p-5 lg:grid-cols-12 lg:items-start lg:gap-5">
          {/* Left 8 cols: Clean Map + Immediately Attached Controls */}
          <section className="flex flex-col gap-2.5 lg:col-span-8 lg:gap-3">
            <div className="h-[clamp(350px,46svh,440px)] w-full sm:h-[520px] lg:h-[clamp(460px,calc(100vh-235px),620px)]">
              <FireMap
                liveForecasts={snapshot.live_forecasts}
                verifiedRounds={snapshot.verified_rounds}
                mapMode={mapMode}
                visualStyle={visualStyle}
                onToggleVisualStyle={setVisualStyle}
                selectedLive={selectedLive}
                selectedAudit={selectedAudit}
                fireSheetOpen={fireSheetOpen}
                focusTrigger={focusTrigger}
                activeProbGrid={activeProbGrid}
                auditReveal={auditReveal}
                onSelectLive={handleOpenLiveFire}
                onSelectAudit={handleOpenAuditFire}
                onDismissSheet={handleMapDismissSheet}
              />
            </div>

            {/* Directly Attached Map Controls (Mode Switch + Live Model Compare OR Proof Slider) */}
            <div className="rounded-2xl border border-white/10 bg-[#10141d] p-3.5 lg:px-4 lg:py-3.5">
              {/* Row 1: Next 12h Forecast vs Proof vs NASA */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="grid w-full grid-cols-2 rounded-full bg-zinc-900 p-0.5 text-xs sm:inline-flex sm:w-auto">
                  <button
                    type="button"
                    onClick={() => {
                      setMapMode("live");
                      handleCloseSheet();
                    }}
                    className={`min-h-[40px] rounded-full px-3.5 py-2 font-semibold transition active:scale-[0.98] sm:min-h-0 sm:py-1.5 cursor-pointer ${
                      mapMode === "live"
                        ? "bg-orange-500 text-zinc-950"
                        : "text-zinc-300 hover:text-white"
                    }`}
                  >
                    Next 12h Forecast
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setMapMode("audit");
                      setFocusTrigger((n) => n + 1);
                      handleCloseSheet();
                    }}
                    className={`min-h-[40px] rounded-full px-3.5 py-2 font-semibold transition active:scale-[0.98] sm:min-h-0 sm:py-1.5 cursor-pointer ${
                      mapMode === "audit"
                        ? "bg-emerald-500 text-zinc-950"
                        : "text-zinc-300 hover:text-white"
                    }`}
                  >
                    Proof vs NASA
                  </button>
                </div>

                {mapMode === "live" && selectedLive && (
                  <span
                    className="hidden rounded-full border border-white/10 bg-zinc-900/90 px-2.5 py-1 text-[11px] font-medium text-zinc-300 tabular-nums sm:inline-flex lg:text-xs"
                    title="NOAA-20 and NOAA-21 VIIRS polar satellites re-scan Australia roughly every 6–12 hours"
                  >
                    {formatNextPassCountdown(selectedLive.next_pass_eta_utc, selectedLive.t0_utc)}
                  </span>
                )}

                {mapMode === "audit" && selectedAudit && (() => {
                  const badge = formatSkillDelta(selectedAudit.consensus_skill_vs_static);
                  return (
                    <span
                      className={`rounded-full px-2.5 py-1 text-xs font-semibold tabular-nums ${
                        badge.isBaseline
                          ? "bg-zinc-800/90 text-zinc-300"
                          : badge.positive
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-amber-500/15 text-amber-300"
                      }`}
                      title={
                        badge.isBaseline
                          ? "Consensus is anchored to the 4-bin climatology baseline while no miner clears the +1% pooled gate"
                          : undefined
                      }
                    >
                      {badge.isBaseline
                        ? `Baseline mode (0%) · N=${nonVoidRounds.length} passes`
                        : `${badge.positive ? `✓ ${badge.text}` : badge.text} vs static (N=${nonVoidRounds.length} passes)`}
                    </span>
                  );
                })()}
              </div>

              {/* Row 2A (Live Mode): Inline AI Model Switcher — single swipeable rail on mobile, wrap on desktop */}
              {mapMode === "live" && selectedLive && (
                <div className="mt-3 border-t border-white/8 pt-3">
                  <div className="mb-2 flex items-center justify-between gap-2 sm:hidden">
                    <span className="text-xs font-medium text-zinc-400">AI Model</span>
                    <span
                      className="rounded-full border border-white/10 bg-zinc-900/90 px-2.5 py-0.5 text-[11px] font-medium text-zinc-300 tabular-nums"
                      title="NOAA-20 and NOAA-21 VIIRS polar satellites re-scan Australia roughly every 6–12 hours"
                    >
                      {formatNextPassCountdown(selectedLive.next_pass_eta_utc, selectedLive.t0_utc)}
                    </span>
                  </div>
                  <div className="no-scrollbar flex items-center gap-1.5 overflow-x-auto pb-0.5 sm:flex-wrap sm:overflow-visible sm:pb-0">
                    <span className="mr-1 hidden text-xs font-medium text-zinc-400 sm:inline">AI Model:</span>
                    <button
                      type="button"
                      onClick={() => setSelectedMinerUid("consensus")}
                      className={`min-h-[34px] shrink-0 whitespace-nowrap rounded-full px-3 py-1 text-xs font-medium transition active:scale-[0.97] sm:min-h-0 sm:px-2.5 cursor-pointer ${
                        selectedMinerUid === "consensus"
                          ? "bg-white text-zinc-950"
                          : "bg-zinc-900 text-zinc-300 hover:bg-zinc-800 hover:text-white"
                      }`}
                    >
                      Consensus
                    </button>
                    {selectedLive.miner_forecasts.map((mf) => {
                      const isLazy = mf.miner_name.toLowerCase().includes("lazy");
                      const isSealed = Boolean(mf.prob_grid_sealed) || !mf.prob_grid || mf.prob_grid.length === 0;
                      return (
                        <button
                          key={mf.uid}
                          type="button"
                          onClick={() => setSelectedMinerUid(mf.uid)}
                          title={
                            isSealed
                              ? "Individual miner grid is sealed until the commit window closes (prevents forecast copying); map displays consensus."
                              : undefined
                          }
                          className={`min-h-[34px] shrink-0 whitespace-nowrap rounded-full px-3 py-1 text-xs font-medium transition active:scale-[0.97] sm:min-h-0 sm:px-2.5 cursor-pointer ${
                            selectedMinerUid === mf.uid
                              ? isLazy
                                ? "bg-red-500 text-zinc-950 font-semibold"
                                : "bg-sky-400 text-zinc-950 font-semibold"
                              : isLazy
                              ? "bg-red-950/45 text-red-300 hover:bg-red-950/75"
                              : mf.weight === 0
                              ? "bg-zinc-900/80 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
                              : "bg-zinc-900 text-zinc-300 hover:bg-zinc-800 hover:text-white"
                          } ${isSealed && selectedMinerUid !== mf.uid ? "opacity-80" : ""}`}
                        >
                          {shortModelChipName(mf.miner_name, mf.weight)}
                          {isSealed ? " · sealed" : ""}
                        </button>
                      );
                    })}
                  </div>
                  <p className="mt-2 text-xs leading-relaxed text-zinc-400">
                    {modelPlainCaption(selectedMinerUid, selectedLive, snapshot.miner_leaderboard)}
                  </p>
                </div>
              )}

              {/* Row 2B (Proof Mode): Crystal-clear Before/After NASA Accuracy Slider */}
              {mapMode === "audit" && selectedAudit && (
                <div className="mt-3 border-t border-white/8 pt-3">
                  <div className="text-xs font-semibold text-white">
                    Did the AI predict this fire accurately?
                  </div>
                  <p className="mt-0.5 text-xs leading-relaxed text-zinc-400">
                    Slide right to overlay where the fire actually burned {selectedAudit.horizon_hours.toFixed(0)} hours later according to NASA satellites (green).
                  </p>
                  <div className="mt-2 flex items-center gap-3">
                    <span className="shrink-0 text-xs font-medium text-orange-300">
                      AI Forecast
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={auditReveal}
                      onChange={(e) => setAuditReveal(Number(e.target.value))}
                      aria-label="Blend between AI Forecast and Actual NASA Fire"
                      className="firespread-range flex-1 cursor-pointer"
                    />
                    <span className="shrink-0 text-xs font-medium text-emerald-300 tabular-nums">
                      Actual Fire ({auditReveal}%)
                    </span>
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Right 4 cols: Docked Fire Detail Inspector on Desktop (when open) OR Region Fire List */}
          <aside className="flex flex-col gap-3 lg:sticky lg:top-[68px] lg:col-span-4">
            {/* Desktop-only Docked Fire Detail Inspector (never blocks map, zoom, or AI Model controls!) */}
            {fireSheetOpen && hasFireDetail && (
              <div className="hidden lg:flex lg:max-h-[calc(100vh-105px)] lg:flex-col rounded-2xl border border-white/12 bg-[#10141d] shadow-[0_14px_36px_rgba(0,0,0,0.45)]">
                <div className="flex items-center justify-between gap-2 border-b border-white/8 px-4 py-2.5">
                  <button
                    type="button"
                    onClick={handleCloseSheet}
                    className="inline-flex items-center gap-1.5 rounded-full px-2 py-1 text-xs font-medium text-zinc-300 transition hover:bg-white/8 hover:text-white cursor-pointer"
                  >
                    <ArrowLeft className="h-3.5 w-3.5" />
                    {mapMode === "live"
                      ? `All active fires (${snapshot.live_forecasts.length})`
                      : `All verified fires (${nonVoidRounds.length})`}
                  </button>
                  <kbd className="rounded border border-white/12 bg-zinc-900 px-1.5 py-0.5 font-mono text-[11px] text-zinc-400">
                    Esc
                  </kbd>
                </div>
                <div className="overflow-y-auto p-4">{fireDetailContent}</div>
              </div>
            )}

            {/* Collapsible Region Fire List (Hidden on Desktop only while Docked Inspector is open; untouched on Mobile!) */}
            <div
              className={`rounded-2xl border border-white/10 bg-[#10141d] p-3.5 sm:p-4 ${
                fireSheetOpen && hasFireDetail ? "lg:hidden" : ""
              }`}
            >
              <button
                type="button"
                onClick={() => setShowFireList((v) => !v)}
                className="flex min-h-[44px] w-full items-center justify-between gap-2 text-left transition active:opacity-80 sm:min-h-0 cursor-pointer"
                aria-expanded={showFireList}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span
                      className={`h-2 w-2 shrink-0 rounded-full ${
                        mapMode === "live" ? "bg-orange-400" : "bg-emerald-400"
                      }`}
                    />
                    <h2 className="text-xs font-semibold text-zinc-100 lg:text-sm">
                      {mapMode === "live"
                        ? `Active Fires in Australia (${snapshot.live_forecasts.length})`
                        : `Past Fires Verified by NASA (${nonVoidRounds.length})`}
                    </h2>
                  </div>
                  {!showFireList && (
                    <p className="mt-1 truncate pl-4 text-xs text-zinc-400">
                      {mapMode === "live"
                        ? selectedLive?.location_name || selectedLive?.region || "Tap to browse locations"
                        : selectedAudit?.location_name || selectedAudit?.region || "Tap to browse verified fires"}
                    </p>
                  )}
                </div>
                <div className="flex shrink-0 items-center gap-1.5 text-xs text-zinc-400">
                  <span>{showFireList ? "Hide" : "Show"}</span>
                  {showFireList ? (
                    <ChevronUp className="h-4 w-4 text-zinc-400" />
                  ) : (
                    <ChevronDown className="h-4 w-4 text-zinc-400" />
                  )}
                </div>
              </button>

              {showFireList && (
                <>
                  <p className="mt-2 hidden border-t border-white/8 pt-2.5 text-xs text-pretty text-zinc-400 lg:block">
                    Click any fire to inspect spread &amp; 24h weather.
                  </p>
                  <div className="mt-3 flex max-h-[420px] flex-col divide-y divide-white/6 overflow-y-auto border-t border-white/8 pt-2 lg:mt-2 lg:max-h-[clamp(420px,calc(100vh-225px),620px)] lg:border-t-0 lg:pt-0">
                    {mapMode === "live"
                      ? snapshot.live_forecasts.map((lf) => {
                          const active = selectedLive?.cluster_id === lf.cluster_id;
                          const rh = riskHeadline(lf.risk_level);
                          return (
                            <button
                              key={lf.cluster_id}
                              type="button"
                              onClick={() => handleOpenLiveFire(lf, true)}
                              className={`flex min-h-[48px] items-center justify-between gap-2 rounded-xl px-2.5 py-2.5 text-left transition active:bg-white/10 sm:min-h-0 cursor-pointer ${
                                active ? "bg-white/8" : "hover:bg-white/5"
                              }`}
                            >
                              <div className="flex min-w-0 items-center gap-2.5">
                                <span className={`h-2 w-2 shrink-0 rounded-full ${rh.dot}`} />
                                <div className="min-w-0">
                                  <div className="truncate text-xs font-medium text-white lg:text-[13px]">
                                    {lf.location_name || lf.region}
                                  </div>
                                  <div className="text-[11px] text-zinc-400 tabular-nums lg:text-xs">
                                    {rh.title} · Wind {degToCompass(lf.weather.wind_to_deg)}{" "}
                                    {lf.weather.wind_speed_kmh.toFixed(0)} km/h
                                  </div>
                                </div>
                              </div>
                              {active && (
                                <span className="shrink-0 rounded-full bg-orange-500/15 px-2 py-0.5 text-[11px] font-medium text-orange-300">
                                  On map
                                </span>
                              )}
                            </button>
                          );
                        })
                      : nonVoidRounds.slice(0, 12).map((vr) => {
                          const active = selectedAudit?.round_id === vr.round_id;
                          return (
                            <button
                              key={vr.round_id}
                              type="button"
                              onClick={() => handleOpenAuditFire(vr, true)}
                              className={`flex min-h-[48px] items-center justify-between gap-2 rounded-xl px-2.5 py-2.5 text-left transition active:bg-white/10 sm:min-h-0 cursor-pointer ${
                                active ? "bg-emerald-500/12" : "hover:bg-white/5"
                              }`}
                            >
                              <div className="min-w-0">
                                <div className="truncate text-xs font-medium text-white lg:text-[13px]">
                                  {vr.location_name || vr.region}
                                </div>
                                <div className="text-[11px] text-zinc-400 tabular-nums lg:text-xs">
                                  Checked {vr.horizon_hours.toFixed(0)}h later by NASA
                                </div>
                              </div>
                              {(() => {
                                const badge = formatSkillDelta(vr.consensus_skill_vs_static);
                                return (
                                  <span
                                    className={`shrink-0 rounded-full px-2 py-0.5 font-mono text-[11px] font-semibold tabular-nums ${
                                      badge.isBaseline
                                        ? "bg-zinc-800/90 text-zinc-300"
                                        : badge.positive
                                        ? "bg-emerald-500/15 text-emerald-300"
                                        : "bg-amber-500/15 text-amber-300"
                                    }`}
                                    title={badge.isBaseline ? "Consensus fell back to 4-bin climatology baseline (0% delta)" : undefined}
                                  >
                                    {badge.text}
                                  </span>
                                );
                              })()}
                            </button>
                          );
                        })}
                  </div>
                </>
              )}
            </div>
          </aside>

          {/* Mobile-Only (< 1024px) Google-Maps-Style Slide-Up / Swipe-Down Fire Detail Bottom Sheet */}
          {fireSheetOpen && hasFireDetail && (
            <>
              <div
                onClick={handleCloseSheet}
                aria-hidden="true"
                className="fixed inset-0 z-30 bg-black/40 backdrop-blur-[1px] lg:hidden"
              />
              <div
                className="fixed inset-x-0 bottom-0 z-40 mx-auto w-full max-w-xl px-2 sm:px-4 lg:hidden"
                style={{
                  transform: `translateY(${sheetDragY}px)`,
                  transition: sheetDragY === 0 ? "transform 220ms cubic-bezier(0.22, 1, 0.36, 1)" : "none",
                }}
              >
                <div
                  ref={sheetScrollRef}
                  onTouchStart={handleSheetTouchStart}
                  onTouchMove={handleSheetTouchMove}
                  onTouchEnd={handleSheetTouchEnd}
                  className="max-h-[75dvh] overflow-y-auto overscroll-contain rounded-t-3xl border-x border-t border-white/15 bg-[#121620]/96 px-4 pb-[max(1.25rem,env(safe-area-inset-bottom))] pt-1 shadow-[0_-16px_50px_rgba(0,0,0,0.75)] backdrop-blur-xl"
                >
                  {/* Swipe-down Handle Bar (drag down or tap to drop down) */}
                  <div
                    onClick={handleCloseSheet}
                    role="button"
                    tabIndex={0}
                    aria-label="Slide down to close fire details"
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") handleCloseSheet();
                    }}
                    className="flex min-h-[36px] w-full touch-none cursor-grab items-center justify-center py-3 active:cursor-grabbing"
                  >
                    <div className="h-1.5 w-12 rounded-full bg-zinc-500/90" />
                  </div>

                  {fireDetailContent}
                </div>
              </div>
            </>
          )}
        </main>
      ) : (
        /* TAB 2: Clean, Scannable AI Network Overview (1-col Mobile, 2-col Command Center on Desktop lg:) */
        <main className="mx-auto flex w-full max-w-[960px] flex-1 flex-col gap-3.5 p-3 sm:gap-5 sm:p-6 lg:max-w-[1280px]">
          {/* 1. Unified Compact Network Status Card */}
          <section className="rounded-2xl border border-white/10 bg-[#10141d] p-4 sm:p-5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-2">
                <span className="h-2 w-2 shrink-0 rounded-full bg-emerald-400" />
                <span className="truncate text-[13px] font-bold text-white sm:text-sm lg:text-base">
                  Bittensor · NetUID #{st.netuid ?? 781}
                </span>
              </div>
              <button
                type="button"
                onClick={() => setShowChainDetails((v) => !v)}
                className="inline-flex min-h-[34px] shrink-0 items-center gap-1 whitespace-nowrap rounded-full border border-white/10 bg-zinc-900 px-2.5 py-1 text-xs font-medium text-zinc-300 transition hover:border-white/20 hover:text-white active:scale-[0.97] sm:min-h-0 sm:px-3 cursor-pointer"
              >
                {showChainDetails ? "Hide details" : "On-chain details"}
                {showChainDetails ? (
                  <ChevronUp className="h-3.5 w-3.5" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5" />
                )}
              </button>
            </div>

            {st.last_weights_fallback ? (
              <div className="mt-3 rounded-xl border border-amber-400/30 bg-amber-500/10 px-3 py-2 text-xs leading-relaxed text-amber-100">
                On-chain fallback sent: miner scores stay at the values below, but the validator submitted
                weight to the subnet owner UID so stale miner weights do not keep earning emissions.
                {st.last_weights_fallback_reason ? ` ${st.last_weights_fallback_reason}` : ""}
              </div>
            ) : null}
            {st.last_weights_success === false ? (
              <div className="mt-3 rounded-xl border border-red-400/30 bg-red-500/10 px-3 py-2 text-xs leading-relaxed text-red-100">
                Latest on-chain weight submission failed
                {st.last_weights_error ? `: ${st.last_weights_error}` : "."} The next scheduled run will retry.
              </div>
            ) : null}

            {/* 3 Clean Headline Metrics */}
            <div className="mt-4 grid grid-cols-3 divide-x divide-white/8 border-t border-white/8 pt-3.5 text-center tabular-nums">
              <div className="px-1">
                <div className="text-xl font-bold text-white sm:text-2xl">
                  {snapshot.miner_leaderboard.length}
                </div>
                <div className="mt-0.5 text-xs text-zinc-400">AI Models</div>
              </div>
              <div className="px-1">
                <div className="text-xl font-bold text-emerald-300 sm:text-2xl">
                  {Math.max(st.verified_rounds_count || 0, nonVoidRounds.length).toLocaleString()}
                </div>
                <div className="mt-0.5 text-xs text-zinc-400">NASA Checks</div>
              </div>
              <div className="px-1">
                <div className="text-xl font-bold text-white sm:text-2xl">
                  {st.detections_24h.toLocaleString()}
                </div>
                <div className="mt-0.5 text-xs text-zinc-400">Hotspots (24h)</div>
              </div>
            </div>

            {/* Expandable Technical & On-Chain Receipts for Judges */}
            {showChainDetails && (
              <div className="mt-4 space-y-2 rounded-xl bg-zinc-900/80 p-3.5 text-xs text-zinc-300 tabular-nums">
                <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                  <div>
                    <span className="text-zinc-400">Latest Weights TX: </span>
                    <span className="font-mono text-emerald-300">
                      {st.last_weights_tx ?? "StartCall Active"}
                    </span>
                    {st.last_weights_block ? (
                      <span className="ml-1 font-mono text-zinc-400">
                        @ {Number(st.last_weights_block).toLocaleString()}
                      </span>
                    ) : null}
                  </div>
                  <div>
                    <span className="text-zinc-400">Weight Mode: </span>
                    <span className="font-mono text-zinc-100">
                      {st.last_weights_fallback ? "owner UID fallback" : st.last_weights_mode || "pending"}
                    </span>
                  </div>
                  <div>
                    <span className="text-zinc-400">Testnet Block: </span>
                    <span className="font-mono text-zinc-100">
                      #{st.current_block?.toLocaleString() ?? "—"}
                    </span>
                  </div>
                  <div>
                    <span className="text-zinc-400">NASA VIIRS (7d): </span>
                    <span className="text-zinc-100">
                      {st.total_detections_7d.toLocaleString()} detections (NOAA-20/21)
                    </span>
                  </div>
                  <div>
                    <span className="text-zinc-400">Cloud Safety: </span>
                    <span className="text-zinc-100">
                      {(() => {
                        const voidedTotal = Math.max(
                          st.voided_cloud_rounds || 0,
                          snapshot.verified_rounds.length - nonVoidRounds.length
                        );
                        return `${voidedTotal} occluded ${voidedTotal === 1 ? "round" : "rounds"} voided`;
                      })()}
                    </span>
                  </div>
                </div>
                <p className="border-t border-white/8 pt-2 text-xs leading-relaxed text-zinc-400">
                  Scoring: 0.60 Brier + 0.40 LogLoss/ln2 · Anti-Static Gate (&ge;+1%) · Anti-Copycat · 1/k² Sybil Dilution · Copernicus 90m DEM Ocean Mask.
                </p>
              </div>
            )}
          </section>

          {/* Desktop 2-Column Command Grid (Mobile remains clean 1-col vertical stack) */}
          <div className="grid grid-cols-1 gap-3.5 sm:gap-5 lg:grid-cols-12 lg:items-start">
            {/* 2. Clean Card-Based AI Model Rankings (Zero Horizontal Scroll!) */}
            <section className="rounded-2xl border border-white/10 bg-[#10141d] p-4 sm:p-5 lg:col-span-5">
              <div className="mb-3 flex items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-bold text-white sm:text-base">AI Model Rankings</h2>
                  <p className="text-xs text-zinc-400">
                    Ranked automatically by accuracy against real NASA satellite passes
                  </p>
                </div>
                <span className="hidden shrink-0 items-center gap-1 whitespace-nowrap rounded-full bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-300 sm:inline-flex lg:hidden xl:inline-flex">
                  <ShieldCheck className="h-3.5 w-3.5 shrink-0" /> Cheaters auto-zeroed
                </span>
              </div>

              <div className="flex flex-col divide-y divide-white/8">
                {[...snapshot.miner_leaderboard]
                  .sort((a, b) =>
                    b.normalized_weight !== a.normalized_weight
                      ? b.normalized_weight - a.normalized_weight
                      : b.avg_skill_vs_static - a.avg_skill_vs_static
                  )
                  .map((m, idx) => {
                  const roundsScored = Number(m.rounds_scored ?? 0);
                  const zeroWeight = m.normalized_weight <= 0.0001;
                  const awaitingFirstPass = zeroWeight && roundsScored === 0;
                  const hardEliminated = zeroWeight && roundsScored > 0 && m.avg_skill_vs_static <= -0.25;
                  const inProbation = zeroWeight && !hardEliminated && roundsScored < 4;
                  const belowGate = zeroWeight && !hardEliminated && !inProbation;
                  const weightPct = Math.min(100, m.normalized_weight * 100);
                  return (
                    <div key={m.uid} className="py-3.5 first:pt-1 last:pb-1 sm:py-3">
                      <div className="flex items-start justify-between gap-3">
                        <div className="min-w-0 flex-1">
                          {/* Consistent mobile hierarchy: Row 1 = rank + status pill, Row 2 = bold model name */}
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[11px] text-zinc-200 tabular-nums">
                              #{idx + 1} · UID {m.uid}
                            </span>
                            <span className="hidden text-sm font-semibold text-white sm:inline">
                              {m.miner_name}
                            </span>
                            {hardEliminated && (
                              <span className="rounded-full bg-red-500/15 px-2 py-0.5 text-[11px] font-semibold text-red-300">
                                Eliminated
                              </span>
                            )}
                            {inProbation && (
                              <span
                                className="rounded-full bg-sky-500/15 px-2 py-0.5 text-[11px] font-semibold text-sky-300"
                                title="New/reset miners complete 4 verified 6–12h NASA passes before emission weight activates"
                              >
                                Probation ({roundsScored}/4)
                              </span>
                            )}
                            {belowGate && (
                              <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-semibold text-amber-300">
                                Below +1% Gate
                              </span>
                            )}
                          </div>
                          <div className="mt-1.5 truncate text-sm font-semibold text-white sm:hidden">
                            {m.miner_name}
                          </div>
                          <p className="mt-0.5 truncate text-xs text-zinc-400 sm:mt-1">{m.model_family}</p>
                        </div>

                        <div className="shrink-0 text-right tabular-nums">
                          <div
                            className={`font-mono text-sm font-bold sm:text-base ${
                              hardEliminated
                                ? "text-red-400"
                                : zeroWeight
                                ? "text-zinc-300"
                                : "text-white"
                            }`}
                          >
                            {weightPct.toFixed(1)}%
                          </div>
                          <div
                            className={`font-mono text-xs font-medium ${
                              awaitingFirstPass
                                ? "text-zinc-400"
                                : m.avg_skill_vs_static > 0
                                ? "text-emerald-300"
                                : hardEliminated
                                ? "text-red-400"
                                : "text-amber-300"
                            }`}
                          >
                            {awaitingFirstPass
                              ? "Awaiting 1st pass"
                              : `${m.avg_skill_vs_static >= 0 ? "+" : ""}${(m.avg_skill_vs_static * 100).toFixed(1)}% vs static`}
                          </div>
                        </div>
                      </div>

                      {/* Clean Weight Bar + Subtle Brier Footnote */}
                      <div className="mt-2.5 flex items-center gap-3 sm:mt-2">
                        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-zinc-800/90">
                          <div
                            className={`h-full rounded-full transition-all ${
                              hardEliminated
                                ? "bg-red-500"
                                : zeroWeight
                                ? "bg-zinc-600"
                                : idx === 0
                                ? "bg-emerald-400"
                                : "bg-orange-400"
                            }`}
                            style={{ width: `${Math.max(zeroWeight ? 0 : 4, weightPct)}%` }}
                          />
                        </div>
                        <span className="shrink-0 font-mono text-[11px] text-zinc-400 tabular-nums">
                          {m.avg_brier > 0 ? `Brier ${m.avg_brier.toFixed(4)}` : "Brier —"}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>

            {/* 3. Clean Paginated Recent NASA Checks (5 per page — zero endless scroll!) */}
            {(() => {
              const perPage = 5;
              const sortedChecks = [...snapshot.verified_rounds].sort((a, b) => {
                if (checksSort === "newest") return 0;
                if (a.voided !== b.voided) return a.voided ? 1 : -1;
                if (checksSort === "best") {
                  return b.consensus_skill_vs_static - a.consensus_skill_vs_static;
                }
                return a.consensus_skill_vs_static - b.consensus_skill_vs_static;
              });
              const totalChecks = sortedChecks.length;
              const totalPages = Math.max(1, Math.ceil(totalChecks / perPage));
              const safePage = Math.min(checksPage, totalPages);
              const startIdx = (safePage - 1) * perPage;
              const pageItems = sortedChecks.slice(startIdx, startIdx + perPage);

              const sortLabel =
                checksSort === "newest"
                  ? "Newest ⇅"
                  : checksSort === "best"
                  ? "Best ↓"
                  : "Lowest ↑";

              const handleCycleSort = () => {
                setChecksSort((prev) =>
                  prev === "newest" ? "best" : prev === "best" ? "lowest" : "newest"
                );
                setChecksPage(1);
              };

              return (
                <section className="rounded-2xl border border-white/10 bg-[#10141d] p-4 sm:p-5 lg:col-span-7">
                  <div className="mb-3 flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <h2 className="text-sm font-bold text-white sm:text-base">Recent NASA Checks</h2>
                      <p className="text-xs text-zinc-400 tabular-nums">
                        {totalChecks} checks · Tap Proof to inspect on map
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={handleCycleSort}
                      title="Cycle sort order: Newest, Best accuracy, Lowest accuracy"
                      className={`min-h-[36px] shrink-0 whitespace-nowrap rounded-full border px-3 py-1 text-xs font-medium transition active:scale-[0.97] sm:min-h-0 cursor-pointer ${
                        checksSort === "newest"
                          ? "border-white/10 bg-zinc-900 text-zinc-200 hover:border-white/20 hover:text-white"
                          : checksSort === "best"
                          ? "border-emerald-500/30 bg-emerald-500/15 text-emerald-300"
                          : "border-amber-500/30 bg-amber-500/15 text-amber-300"
                      }`}
                    >
                      {sortLabel}
                    </button>
                  </div>

                  <div className="flex flex-col divide-y divide-white/8">
                    {pageItems.map((r) => (
                        <div
                          key={r.round_id}
                          className="flex items-center justify-between gap-3 py-3 first:pt-1 last:pb-1 sm:py-2.5"
                        >
                          <div className="min-w-0">
                            <div className="truncate text-[13px] font-medium text-white sm:text-sm">
                              {r.location_name || r.region}
                            </div>
                            <div className="mt-0.5 text-xs text-zinc-400 tabular-nums">
                              {r.voided
                                ? `Skipped · ${r.void_reason}`
                                : `Checked ${r.horizon_hours.toFixed(0)}h later · Brier ${r.consensus_brier.toFixed(3)}`}
                            </div>
                          </div>

                          <div className="flex shrink-0 items-center gap-2">
                            {r.voided ? (
                              <span className="rounded-full bg-zinc-800 px-2.5 py-1 text-[11px] font-medium text-zinc-300 sm:py-0.5">
                                Voided
                              </span>
                            ) : (
                              <>
                                {(() => {
                                  const badge = formatSkillDelta(r.consensus_skill_vs_static);
                                  return (
                                    <span
                                      className={`rounded-full px-2.5 py-0.5 font-mono text-xs font-semibold tabular-nums ${
                                        badge.isBaseline
                                          ? "bg-zinc-800/90 text-zinc-300"
                                          : badge.positive
                                          ? "bg-emerald-500/15 text-emerald-300"
                                          : "bg-amber-500/15 text-amber-300"
                                      }`}
                                      title={badge.isBaseline ? "Consensus fell back to 4-bin climatology baseline (0% delta)" : undefined}
                                    >
                                      {badge.text}
                                    </span>
                                  );
                                })()}
                                <button
                                  type="button"
                                  onClick={() => {
                                    handleInspectAuditOnMap(r);
                                    window.scrollTo({ top: 0, behavior: "smooth" });
                                  }}
                                  className="min-h-[36px] rounded-full bg-white px-3.5 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-zinc-200 active:scale-[0.96] sm:min-h-0 sm:px-3 sm:py-1 cursor-pointer"
                                >
                                  Proof
                                </button>
                              </>
                            )}
                          </div>
                        </div>
                    ))}
                  </div>

                  {totalPages > 1 && (
                    <div className="mt-3 flex items-center justify-between gap-2 border-t border-white/8 pt-3">
                      <button
                        type="button"
                        disabled={safePage <= 1}
                        onClick={() => setChecksPage((p) => Math.max(1, p - 1))}
                        className="min-h-[40px] min-w-[78px] rounded-full border border-white/10 bg-zinc-900 px-4 py-2 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-35 sm:min-h-0 sm:min-w-0 sm:px-3.5 sm:py-1.5 cursor-pointer"
                      >
                        Prev
                      </button>
                      <span className="text-xs font-medium text-zinc-400 tabular-nums">
                        Page <span className="font-mono text-white">{safePage}</span> / {totalPages}
                      </span>
                      <button
                        type="button"
                        disabled={safePage >= totalPages}
                        onClick={() => setChecksPage((p) => Math.min(totalPages, p + 1))}
                        className="min-h-[40px] min-w-[78px] rounded-full border border-white/10 bg-zinc-900 px-4 py-2 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-35 sm:min-h-0 sm:min-w-0 sm:px-3.5 sm:py-1.5 cursor-pointer"
                      >
                        Next
                      </button>
                    </div>
                  )}
                </section>
              );
            })()}
          </div>
        </main>
      )}

      {/* Minimal Safety Disclaimer & Live Sync Status Footer */}
      <footer className="mt-auto border-t border-white/6 bg-[#090b10] px-4 pb-[max(0.75rem,env(safe-area-inset-bottom))] pt-3 text-center text-xs text-zinc-400">
        <div className="mx-auto flex max-w-[1440px] flex-col items-center gap-1 lg:flex-row lg:justify-between">
          <div
            className="flex flex-wrap items-center justify-center gap-x-2 text-zinc-300 tabular-nums"
            title={`Data source: ${dataSource === "supabase" ? "Live Supabase REST" : "Bundled fallback snapshot"} · Generated ${snapshot.generated_at_utc}`}
          >
            <span className="inline-flex items-center gap-1.5">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  dataSource === "supabase" ? "bg-emerald-400" : "bg-amber-400"
                }`}
              />
              {dataSource === "supabase" ? "Live Supabase" : "Fallback Snapshot"} ·{" "}
              {formatUpdatedAgo(snapshot.generated_at_utc).replace("Updated ", "")}
            </span>
            <span>·</span>
            <span className="text-zinc-400">NASA VIIRS + MODIS (~3–6h pass cycle)</span>
          </div>
          <p className="text-xs text-zinc-400">
            Experimental AI forecast — not an official emergency alert. Follow local fire authorities.
          </p>
        </div>
      </footer>
    </div>
  );
}
