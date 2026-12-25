"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  CloudOff,
  CloudRain,
  Compass,
  Droplets,
  Flame,
  Layers,
  Radio,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Thermometer,
  Wind,
} from "lucide-react";
import FireMap from "./FireMap";
import { degToCompass, loadFireSpreadData } from "@/lib/data";
import type { FireSpreadSnapshot, LiveForecast, VerifiedRound } from "@/lib/types";

export default function FireSpreadDashboard() {
  const [snapshot, setSnapshot] = useState<FireSpreadSnapshot | null>(null);
  const [dataSource, setDataSource] = useState<"supabase" | "snapshot">("snapshot");
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [mainTab, setMainTab] = useState<"map" | "engine">("map");
  const [mapMode, setMapMode] = useState<"live" | "audit">("live");
  const [selectedLive, setSelectedLive] = useState<LiveForecast | null>(null);
  const [selectedAudit, setSelectedAudit] = useState<VerifiedRound | null>(null);
  const [selectedMinerUid, setSelectedMinerUid] = useState<number | "consensus">("consensus");
  const [auditReveal, setAuditReveal] = useState<number>(85);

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
    fetchLatest(true);
    const timer = setInterval(() => {
      fetchLatest(false);
    }, 5 * 60 * 1000);
    return () => clearInterval(timer);
  }, [fetchLatest]);

  const activeProbGrid = useMemo(() => {
    if (mapMode === "audit") {
      return selectedAudit?.consensus_prob_grid ?? null;
    }
    if (!selectedLive) return null;
    if (selectedMinerUid === "consensus") {
      return selectedLive.consensus_prob_grid;
    }
    const found = selectedLive.miner_forecasts.find((m) => m.uid === selectedMinerUid);
    return found ? found.prob_grid : selectedLive.consensus_prob_grid;
  }, [mapMode, selectedLive, selectedAudit, selectedMinerUid]);

  if (error) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-zinc-950 p-6 text-zinc-200">
        <div className="max-w-md rounded-2xl border border-red-500/40 bg-red-950/20 p-6">
          <h1 className="text-lg font-semibold text-red-300">Unable to load FireSpread feed</h1>
          <p className="mt-2 text-sm text-zinc-400">{error}</p>
        </div>
      </div>
    );
  }

  if (!snapshot) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-zinc-950 text-zinc-300">
        <div className="flex items-center gap-3 text-sm">
          <Flame className="h-5 w-5 animate-pulse text-orange-500" />
          Loading live NASA FIRMS VIIRS Australia telemetry & Bittensor Testnet state...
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
    setMainTab("map");
  };

  return (
    <div className="flex min-h-screen flex-col bg-[#07090e] text-zinc-100">
      {/* Top Command Header */}
      <header className="sticky top-0 z-30 border-b border-zinc-800/80 bg-[#07090e]/90 backdrop-blur-xl">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-orange-500 to-red-600 shadow-lg shadow-orange-600/25">
              <Flame className="h-5 w-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-white">FireSpread</h1>
                <span className="rounded-full border border-orange-500/40 bg-orange-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-orange-300">
                  Phase-1: Australia
                </span>
              </div>
              <p className="text-xs text-zinc-400">
                6–12h wildfire spread probabilities verified automatically against NASA FIRMS satellites
              </p>
            </div>
          </div>

          {/* Primary 2-Tab Navigation */}
          <div className="flex items-center rounded-xl border border-zinc-800 bg-zinc-900/80 p-1">
            <button
              type="button"
              onClick={() => setMainTab("map")}
              className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition cursor-pointer ${
                mainTab === "map"
                  ? "bg-orange-500 text-white shadow-sm"
                  : "text-zinc-400 hover:text-zinc-100"
              }`}
            >
              <Compass className="h-3.5 w-3.5" />
              Live Satellite Map
            </button>
            <button
              type="button"
              onClick={() => setMainTab("engine")}
              className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition cursor-pointer ${
                mainTab === "engine"
                  ? "bg-orange-500 text-white shadow-sm"
                  : "text-zinc-400 hover:text-zinc-100"
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              Bittensor Subnet Engine
            </button>
          </div>

          {/* Live Testnet Status Pill (Zero-Wallet Proof) */}
          <div className="flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-950/30 px-3 py-1.5 text-xs">
            <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse" />
            <span className="font-semibold text-emerald-300">
              Bittensor Testnet {st.netuid !== null ? `· NetUID #${st.netuid}` : "· Registering Slot"}
            </span>
            {st.current_block && (
              <span className="hidden font-mono text-[11px] text-zinc-400 sm:inline">
                · Block #{st.current_block.toLocaleString()}
              </span>
            )}
            <span className="hidden text-[11px] text-zinc-400 md:inline">
              · {dataSource === "supabase" ? "Supabase Live" : "NASA Snapshot"}
            </span>
            <button
              type="button"
              onClick={() => fetchLatest(false)}
              disabled={refreshing}
              title="Refresh latest NASA VIIRS & Supabase data"
              className="ml-0.5 rounded-full p-1 text-emerald-300 transition hover:bg-emerald-500/20 disabled:opacity-50 cursor-pointer"
              aria-label="Refresh live data"
            >
              <RefreshCw className={`h-3 w-3 ${refreshing ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      {mainTab === "map" ? (
        <main className="mx-auto grid w-full max-w-[1600px] flex-1 grid-cols-1 gap-4 p-4 lg:grid-cols-12">
          {/* Left 8 cols: Interactive 3D Satellite Map + Time-Machine Slider */}
          <section className="flex flex-col gap-3 lg:col-span-8">
            <div className="h-[540px] w-full lg:h-[670px]">
              <FireMap
                liveForecasts={snapshot.live_forecasts}
                verifiedRounds={snapshot.verified_rounds}
                mapMode={mapMode}
                selectedLive={selectedLive}
                selectedAudit={selectedAudit}
                activeProbGrid={activeProbGrid}
                auditReveal={auditReveal}
                onSelectLive={(lf) => {
                  setSelectedLive(lf);
                  setMapMode("live");
                }}
                onSelectAudit={(vr) => {
                  setSelectedAudit(vr);
                  setMapMode("audit");
                }}
              />
            </div>

            {/* Time-Machine Satellite Audit Bar */}
            {mapMode === "audit" && selectedAudit && (
              <div className="rounded-2xl border border-emerald-500/35 bg-zinc-900/90 p-4 backdrop-blur-md">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2 text-xs font-semibold text-emerald-300">
                      <CheckCircle2 className="h-4 w-4" />
                      TIME-MACHINE SATELLITE AUDIT · {selectedAudit.round_id}
                    </div>
                    <p className="mt-0.5 text-xs text-zinc-400">
                      Locked before overpass ({new Date(selectedAudit.t0_utc).toUTCString()}) → Verified against real NASA VIIRS pass{" "}
                      {selectedAudit.horizon_hours.toFixed(1)}h later.
                    </p>
                  </div>
                  <div className="flex items-center gap-3 text-xs">
                    <div className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1">
                      <span className="text-zinc-400">Consensus Brier: </span>
                      <span className="font-mono font-bold text-emerald-300">
                        {selectedAudit.consensus_brier.toFixed(4)}
                      </span>
                    </div>
                    <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono font-bold text-emerald-300">
                      {selectedAudit.consensus_skill_vs_static >= 0 ? "+" : ""}
                      {(selectedAudit.consensus_skill_vs_static * 100).toFixed(1)}% vs Lazy Static
                    </div>
                  </div>
                </div>

                <div className="mt-3 flex items-center gap-4">
                  <span className="text-[11px] font-medium text-orange-300">T0 Prediction</span>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    value={auditReveal}
                    onChange={(e) => setAuditReveal(Number(e.target.value))}
                    className="h-1.5 flex-1 cursor-pointer accent-emerald-400"
                  />
                  <span className="text-[11px] font-medium text-emerald-300">
                    T+{selectedAudit.horizon_hours.toFixed(0)}h Actual NASA Satellite ({auditReveal}%)
                  </span>
                </div>
              </div>
            )}
          </section>

          {/* Right 4 cols: Citizen Advisory & Interactive Controls */}
          <aside className="flex flex-col gap-3 lg:col-span-4">
            {/* Mode Switcher: Live Forecast vs Time-Machine Audit */}
            <div className="grid grid-cols-2 gap-2 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-1.5">
              <button
                type="button"
                onClick={() => setMapMode("live")}
                className={`rounded-xl px-3 py-2 text-xs font-semibold transition cursor-pointer ${
                  mapMode === "live"
                    ? "bg-orange-500/20 text-orange-200 ring-1 ring-orange-500/50"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Live 12h Forecasts ({snapshot.live_forecasts.length})
              </button>
              <button
                type="button"
                onClick={() => setMapMode("audit")}
                className={`rounded-xl px-3 py-2 text-xs font-semibold transition cursor-pointer ${
                  mapMode === "audit"
                    ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/50"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Verified Satellite Truth ({nonVoidRounds.length})
              </button>
            </div>

            {/* Citizen Advisory Card */}
            {mapMode === "live" && selectedLive && (
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/80 p-4">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-[11px] font-medium uppercase tracking-wider text-zinc-400">
                      Selected Active Bushfire
                    </div>
                    <h2 className="mt-0.5 text-base font-bold text-white">
                      {selectedLive.location_name || selectedLive.region}
                    </h2>
                    <a
                      href={`https://maps.google.com/?q=${(selectedLive.hotspot_lat ?? selectedLive.center_lat).toFixed(5)},${(selectedLive.hotspot_lon ?? selectedLive.center_lon).toFixed(5)}&ll=${(selectedLive.hotspot_lat ?? selectedLive.center_lat).toFixed(5)},${(selectedLive.hotspot_lon ?? selectedLive.center_lon).toFixed(5)}&t=k&z=15`}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="mt-0.5 inline-flex items-center gap-1 font-mono text-[11px] text-sky-400 hover:text-sky-300"
                    >
                      {(selectedLive.hotspot_lat ?? selectedLive.center_lat).toFixed(4)},{" "}
                      {(selectedLive.hotspot_lon ?? selectedLive.center_lon).toFixed(4)} · Google Maps Satellite ↗
                    </a>
                  </div>
                  <span
                    className={`shrink-0 rounded-full px-2.5 py-1 text-[11px] font-bold ${
                      selectedLive.risk_level === "EXTREME"
                        ? "border border-red-500/50 bg-red-500/20 text-red-300"
                        : selectedLive.risk_level === "HIGH"
                        ? "border border-orange-500/50 bg-orange-500/20 text-orange-300"
                        : "border border-yellow-500/40 bg-yellow-500/15 text-yellow-200"
                    }`}
                  >
                    {selectedLive.risk_level} RISK
                  </span>
                </div>

                <p className="mt-2.5 rounded-xl border border-zinc-800 bg-zinc-950/80 p-3 text-xs leading-relaxed text-zinc-200">
                  {selectedLive.advisory_text}
                </p>

                <div className="mt-3 grid grid-cols-3 gap-2">
                  <div className="rounded-xl border border-zinc-800/80 bg-zinc-950/60 p-2.5">
                    <div className="flex items-center gap-1 text-[10px] text-zinc-400">
                      <Wind className="h-3 w-3 text-sky-400" /> Wind Push
                    </div>
                    <div className="mt-1 text-sm font-bold text-white">
                      {degToCompass(selectedLive.weather.wind_to_deg)} · {selectedLive.weather.wind_speed_kmh.toFixed(0)} km/h
                    </div>
                  </div>
                  <div className="rounded-xl border border-zinc-800/80 bg-zinc-950/60 p-2.5">
                    <div className="flex items-center gap-1 text-[10px] text-zinc-400">
                      <Thermometer className="h-3 w-3 text-orange-400" /> Heat / RH
                    </div>
                    <div className="mt-1 text-sm font-bold text-white">
                      {selectedLive.weather.temp_c.toFixed(0)}°C · {selectedLive.weather.rh_pct.toFixed(0)}%
                    </div>
                  </div>
                  <div className="rounded-xl border border-zinc-800/80 bg-zinc-950/60 p-2.5">
                    <div className="flex items-center gap-1 text-[10px] text-zinc-400">
                      <Radio className="h-3 w-3 text-emerald-400" /> Consensus
                    </div>
                    <div className="mt-1 text-sm font-bold text-emerald-300">
                      {selectedLive.miner_agreement_pct.toFixed(0)}% Agree
                    </div>
                  </div>
                </div>

                {/* 24h Fire Weather, Rain Relief & Wind-Shift Timeline */}
                {selectedLive.weather_outlook && selectedLive.weather_outlook.steps.length > 0 && (
                  <div className="mt-3 rounded-xl border border-zinc-800/90 bg-zinc-950/75 p-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="flex items-center gap-1.5 text-[11px] font-semibold text-zinc-200">
                        <CloudRain className="h-3.5 w-3.5 text-sky-400" />
                        24h Fire Weather &amp; Rain Relief
                      </span>
                      <span className="font-mono text-[10px] text-zinc-400">
                        {selectedLive.weather_outlook.rain_total_24h_mm.toFixed(1)} mm / 24h
                      </span>
                    </div>

                    {/* Rain Relief Status Pill */}
                    <div
                      className={`mt-2 flex items-start gap-2 rounded-lg border px-2.5 py-1.5 text-[11px] leading-snug ${
                        selectedLive.weather_outlook.rain_relief_level === "SUPPRESSION_LIKELY"
                          ? "border-emerald-500/40 bg-emerald-950/40 text-emerald-200"
                          : selectedLive.weather_outlook.rain_relief_level === "LIGHT_DAMPENING"
                          ? "border-sky-500/40 bg-sky-950/40 text-sky-200"
                          : "border-zinc-800 bg-zinc-900/70 text-zinc-300"
                      }`}
                    >
                      <Droplets
                        className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${
                          selectedLive.weather_outlook.rain_total_24h_mm >= 1.0
                            ? "text-sky-400"
                            : "text-zinc-500"
                        }`}
                      />
                      <span>{selectedLive.weather_outlook.rain_relief_text}</span>
                    </div>

                    {/* Wind-Shift Alert Pill */}
                    <div
                      className={`mt-1.5 flex items-start gap-2 rounded-lg border px-2.5 py-1.5 text-[11px] leading-snug ${
                        selectedLive.weather_outlook.wind_shift_alert.detected
                          ? "border-amber-500/45 bg-amber-950/35 text-amber-200"
                          : "border-zinc-800/80 bg-zinc-900/50 text-zinc-400"
                      }`}
                    >
                      <Wind
                        className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${
                          selectedLive.weather_outlook.wind_shift_alert.detected
                            ? "text-amber-400"
                            : "text-sky-400/70"
                        }`}
                      />
                      <span>{selectedLive.weather_outlook.wind_shift_alert.summary}</span>
                    </div>

                    {/* 3-Hour Scrollable Timeline */}
                    <div className="mt-2.5 grid grid-cols-4 gap-1.5 sm:grid-cols-8 lg:grid-cols-4">
                      {selectedLive.weather_outlook.steps.map((step) => {
                        const hasRain = step.precip_3h_mm >= 0.2;
                        return (
                          <div
                            key={step.offset_h}
                            className={`flex flex-col items-center rounded-lg border px-1.5 py-1.5 text-center ${
                              hasRain
                                ? "border-sky-500/45 bg-sky-950/35"
                                : "border-zinc-800/80 bg-zinc-900/60"
                            }`}
                          >
                            <span className="font-mono text-[10px] font-semibold text-zinc-400">
                              {step.offset_h === 0 ? "Now" : `+${step.offset_h}h`}
                            </span>
                            <span
                              className={`mt-0.5 font-mono text-[10px] font-bold ${
                                hasRain ? "text-sky-300" : "text-zinc-500"
                              }`}
                            >
                              {hasRain ? `${step.precip_3h_mm.toFixed(1)}mm` : "0mm"}
                            </span>
                            <span className="mt-0.5 text-[11px] font-bold text-white">
                              {step.temp_c.toFixed(0)}°
                            </span>
                            <span className="text-[9px] text-zinc-400">
                              {degToCompass(step.wind_to_deg)} {step.wind_speed_kmh.toFixed(0)}k
                            </span>
                            <span className="text-[9px] text-zinc-500">RH {step.rh_pct.toFixed(0)}%</span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Compare Individual Bittensor Miners on Map */}
                <div className="mt-4">
                  <div className="mb-1.5 flex items-center justify-between text-[11px] font-semibold text-zinc-300">
                    <span className="flex items-center gap-1.5">
                      <Layers className="h-3.5 w-3.5 text-orange-400" />
                      Overlay Layer on Map
                    </span>
                    <span className="text-[10px] text-zinc-500">Click to compare miners</span>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    <button
                      type="button"
                      onClick={() => setSelectedMinerUid("consensus")}
                      className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition cursor-pointer ${
                        selectedMinerUid === "consensus"
                          ? "border-orange-400 bg-orange-500/25 text-orange-100"
                          : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      Weighted Consensus
                    </button>
                    {selectedLive.miner_forecasts.map((mf) => (
                      <button
                        key={mf.uid}
                        type="button"
                        onClick={() => setSelectedMinerUid(mf.uid)}
                        className={`rounded-lg border px-2.5 py-1 text-[11px] font-medium transition cursor-pointer ${
                          selectedMinerUid === mf.uid
                            ? "border-sky-400 bg-sky-500/20 text-sky-100"
                            : mf.weight === 0
                            ? "border-red-900/60 bg-red-950/20 text-red-400/90 hover:border-red-500/50"
                            : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200"
                        }`}
                      >
                        UID {mf.uid}: {mf.miner_name.split("-")[0]} ({(mf.weight * 100).toFixed(0)}%)
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {/* Quick-Jump Cluster List */}
            <div className="flex-1 overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
              <div className="mb-2 flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                  {mapMode === "live"
                    ? "Active Australia Fire Clusters (Click to Fly)"
                    : "Settled NASA Satellite Rounds (Click to Audit)"}
                </h3>
                <span className="font-mono text-[11px] text-zinc-500">
                  {st.detections_24h.toLocaleString()} VIIRS / 24h
                </span>
              </div>

              <div className="flex max-h-[290px] flex-col gap-2 overflow-y-auto pr-1">
                {mapMode === "live"
                  ? snapshot.live_forecasts.map((lf) => {
                      const active = selectedLive?.cluster_id === lf.cluster_id;
                      return (
                        <button
                          key={lf.cluster_id}
                          type="button"
                          onClick={() => setSelectedLive(lf)}
                          className={`flex items-center justify-between rounded-xl border p-2.5 text-left transition cursor-pointer ${
                            active
                              ? "border-orange-500/60 bg-orange-500/15"
                              : "border-zinc-800/80 bg-zinc-950/70 hover:border-zinc-700"
                          }`}
                        >
                          <div>
                            <div className="text-xs font-semibold text-white">
                              {lf.location_name || lf.region}
                            </div>
                            <div className="mt-0.5 text-[11px] text-zinc-400">
                              {lf.active_pixel_count} active pixels · {lf.spread_km_7d.toFixed(1)} km 7d spread ·{" "}
                              {lf.max_frp.toFixed(0)} MW
                            </div>
                          </div>
                          <span className="shrink-0 rounded-md bg-zinc-900 px-2 py-1 font-mono text-[10px] font-semibold text-orange-300">
                            {degToCompass(lf.weather.wind_to_deg)} {lf.weather.wind_speed_kmh.toFixed(0)}kph
                          </span>
                        </button>
                      );
                    })
                  : nonVoidRounds.slice(0, 12).map((vr) => {
                      const active = selectedAudit?.round_id === vr.round_id;
                      return (
                        <button
                          key={vr.round_id}
                          type="button"
                          onClick={() => setSelectedAudit(vr)}
                          className={`flex items-center justify-between rounded-xl border p-2.5 text-left transition cursor-pointer ${
                            active
                              ? "border-emerald-500/60 bg-emerald-500/15"
                              : "border-zinc-800/80 bg-zinc-950/70 hover:border-zinc-700"
                          }`}
                        >
                          <div>
                            <div className="text-xs font-semibold text-white">
                              {vr.location_name || vr.region}
                            </div>
                            <div className="mt-0.5 flex items-center gap-2 text-[11px] text-zinc-400">
                              <Clock className="h-3 w-3" />
                              {vr.horizon_hours.toFixed(1)}h gap · {vr.newly_ignited_cells} new cells
                            </div>
                          </div>
                          <span className="rounded-md border border-emerald-500/30 bg-emerald-950/60 px-2 py-1 font-mono text-[10px] font-bold text-emerald-300">
                            +{(vr.consensus_skill_vs_static * 100).toFixed(0)}% Skill
                          </span>
                        </button>
                      );
                    })}
              </div>
            </div>
          </aside>
        </main>
      ) : (
        /* TAB 2: Live Bittensor Engine, Miner Leaderboard & Verified Rounds */
        <main className="mx-auto flex w-full max-w-[1500px] flex-1 flex-col gap-6 p-4 md:p-6">
          {/* KPI Strip */}
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <div className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
              <div className="text-xs text-zinc-400">Australia VIIRS Detections (7d)</div>
              <div className="mt-1 text-2xl font-bold text-white">
                {st.total_detections_7d.toLocaleString()}
              </div>
              <div className="mt-1 text-[11px] text-orange-300">
                {st.detections_24h.toLocaleString()} in last 24h · NOAA-20 & NOAA-21
              </div>
            </div>
            <div className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
              <div className="text-xs text-zinc-400">Active Spreading Clusters</div>
              <div className="mt-1 text-2xl font-bold text-white">{st.active_clusters_count}</div>
              <div className="mt-1 text-[11px] text-zinc-400">Static industrial flares filtered out</div>
            </div>
            <div className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
              <div className="text-xs text-zinc-400">Verified Satellite Rounds</div>
              <div className="mt-1 text-2xl font-bold text-emerald-300">{st.verified_rounds_count}</div>
              <div className="mt-1 flex items-center gap-1 text-[11px] text-zinc-400">
                <CloudOff className="h-3 w-3 text-sky-400" />
                {st.voided_cloud_rounds} cloud-obscured round(s) safely voided
              </div>
            </div>
            <div className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
              <div className="text-xs text-zinc-400">Bittensor Testnet Status</div>
              <div className="mt-1 text-2xl font-bold text-white">
                {st.netuid !== null ? `NetUID #${st.netuid}` : "Slot Pending"}
              </div>
              <div className="mt-1 font-mono text-[11px] text-zinc-400">
                {st.current_block ? `Block #${st.current_block.toLocaleString()}` : "Connected to test.finney"}
              </div>
            </div>
          </div>

          {/* Miner Leaderboard Table */}
          <section className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-bold text-white">
                  Live Miner Competition & Yuma Consensus Weights
                </h2>
                <p className="text-xs text-zinc-400">
                  Scored strictly by Proper Scoring Rule (0.6 Brier + 0.4 Log-Loss) against real NASA VIIRS passes. Lazy static miners and copycats collapse to 0.00%.
                </p>
              </div>
              <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-semibold text-emerald-300">
                Zero Subjective LLM-as-a-Judge
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-zinc-800 text-[11px] uppercase tracking-wider text-zinc-400">
                    <th className="pb-2.5 pr-4">UID</th>
                    <th className="pb-2.5 pr-4">Miner / Strategy</th>
                    <th className="pb-2.5 pr-4">Hotkey</th>
                    <th className="pb-2.5 pr-4">Avg Brier (↓)</th>
                    <th className="pb-2.5 pr-4">Skill vs Static (↑)</th>
                    <th className="pb-2.5 pr-4">Status</th>
                    <th className="pb-2.5">Yuma Weight</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-800/70">
                  {snapshot.miner_leaderboard.map((m) => {
                    const isZero = m.normalized_weight <= 0.0001;
                    return (
                      <tr key={m.uid} className={isZero ? "bg-red-950/10" : ""}>
                        <td className="py-3 pr-4 font-mono font-bold text-zinc-200">#{m.uid}</td>
                        <td className="py-3 pr-4">
                          <div className="font-semibold text-white">{m.miner_name}</div>
                          <div className="text-[11px] text-zinc-400">{m.model_family}</div>
                        </td>
                        <td className="py-3 pr-4 font-mono text-[11px] text-zinc-400">
                          {m.hotkey.slice(0, 8)}…{m.hotkey.slice(-6)}
                        </td>
                        <td className="py-3 pr-4 font-mono font-semibold text-zinc-200">
                          {m.avg_brier.toFixed(4)}
                        </td>
                        <td
                          className={`py-3 pr-4 font-mono font-bold ${
                            m.avg_skill_vs_static > 0 ? "text-emerald-300" : "text-red-400"
                          }`}
                        >
                          {m.avg_skill_vs_static >= 0 ? "+" : ""}
                          {(m.avg_skill_vs_static * 100).toFixed(1)}%
                        </td>
                        <td className="py-3 pr-4">
                          {isZero ? (
                            <span className="inline-flex items-center gap-1 rounded-full border border-red-500/40 bg-red-500/15 px-2 py-0.5 text-[10px] font-bold text-red-300">
                              <ShieldAlert className="h-3 w-3" /> ELIMINATED (0%)
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-bold text-emerald-300">
                              <ShieldCheck className="h-3 w-3" /> EARNING
                            </span>
                          )}
                        </td>
                        <td className="w-44 py-3">
                          <div className="flex items-center gap-2">
                            <div className="h-2 flex-1 overflow-hidden rounded-full bg-zinc-800">
                              <div
                                className={`h-full rounded-full ${
                                  isZero ? "bg-red-500" : "bg-gradient-to-r from-orange-500 to-emerald-400"
                                }`}
                                style={{ width: `${Math.max(2, m.normalized_weight * 100)}%` }}
                              />
                            </div>
                            <span className="w-12 text-right font-mono font-bold text-white">
                              {(m.normalized_weight * 100).toFixed(1)}%
                            </span>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Anti-Gaming Defense Guarantees */}
          <section className="grid grid-cols-1 gap-3 md:grid-cols-4">
            {[
              {
                title: "Anti-Static Skill Gate",
                desc: "Any miner failing to beat the static persistence baseline earns strictly 0.00% emissions.",
              },
              {
                title: "Delayed Copycat Hard-Zero",
                desc: "Forecasts with >= 0.985 similarity arriving >15ms after an originator are zeroed out.",
              },
              {
                title: "Quadratic Sybil Dilution",
                desc: "Cloning 1 model across k simultaneous hotkeys multiplies each seat by 1/k² (net loss).",
              },
              {
                title: "Cloud-Aware Voiding",
                desc: "Passes with >85% cloud cover automatically void to protect honest miners from satellite occlusion.",
              },
            ].map((card) => (
              <div key={card.title} className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-4">
                <div className="flex items-center gap-2 text-xs font-bold text-orange-300">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  {card.title}
                </div>
                <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">{card.desc}</p>
              </div>
            ))}
          </section>

          {/* Verified Satellite Settlement Log */}
          <section className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5">
            <h2 className="mb-3 text-base font-bold text-white">
              Verified Satellite Settlement Rounds (NASA VIIRS Ground Truth)
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-zinc-800 text-[11px] uppercase tracking-wider text-zinc-400">
                    <th className="pb-2 pr-3">Region / Round</th>
                    <th className="pb-2 pr-3">Horizon</th>
                    <th className="pb-2 pr-3">Cloud</th>
                    <th className="pb-2 pr-3">Static Brier</th>
                    <th className="pb-2 pr-3">Consensus Brier</th>
                    <th className="pb-2 pr-3">Skill</th>
                    <th className="pb-2 pr-3">Testnet Blocks</th>
                    <th className="pb-2 text-right">Audit</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-800/70">
                  {snapshot.verified_rounds.map((r) => (
                    <tr key={r.round_id}>
                      <td className="py-2.5 pr-3">
                        <div className="font-semibold text-white">{r.location_name || r.region}</div>
                        <div className="font-mono text-[10px] text-zinc-500">{r.round_id}</div>
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-zinc-300">{r.horizon_hours.toFixed(1)}h</td>
                      <td className="py-2.5 pr-3 font-mono text-zinc-400">{r.cloud_cover_pct.toFixed(0)}%</td>
                      <td className="py-2.5 pr-3 font-mono text-zinc-400">
                        {r.voided ? "—" : r.static_baseline_brier.toFixed(4)}
                      </td>
                      <td className="py-2.5 pr-3 font-mono font-semibold text-emerald-300">
                        {r.voided ? "VOIDED" : r.consensus_brier.toFixed(4)}
                      </td>
                      <td className="py-2.5 pr-3 font-mono font-bold text-emerald-300">
                        {r.voided
                          ? r.void_reason
                          : `${r.consensus_skill_vs_static >= 0 ? "+" : ""}${(r.consensus_skill_vs_static * 100).toFixed(1)}%`}
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-[11px] text-zinc-400">
                        {r.commit_block && r.settle_block
                          ? `#${r.commit_block} → #${r.settle_block}`
                          : "Local"}
                      </td>
                      <td className="py-2.5 text-right">
                        {!r.voided && (
                          <button
                            type="button"
                            onClick={() => handleInspectAuditOnMap(r)}
                            className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-semibold text-emerald-200 transition hover:bg-emerald-500/25 cursor-pointer"
                          >
                            Inspect on Map
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </main>
      )}
    </div>
  );
}
