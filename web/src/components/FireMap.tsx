"use client";

import { useEffect, useMemo, useRef } from "react";
import maplibregl from "maplibre-gl";
import type { LiveForecast, VerifiedRound } from "@/lib/types";

interface FireMapProps {
  liveForecasts: LiveForecast[];
  verifiedRounds: VerifiedRound[];
  mapMode: "live" | "audit";
  selectedLive: LiveForecast | null;
  selectedAudit: VerifiedRound | null;
  activeProbGrid: number[][] | null;
  auditReveal: number; // 0 = T0 prediction only, 100 = full T1 NASA satellite ground truth overlay
  onSelectLive: (item: LiveForecast) => void;
  onSelectAudit: (item: VerifiedRound) => void;
}

function buildGridGeoJSON(
  centerLat: number,
  centerLon: number,
  grid: number[][],
  threshold: number,
  cellSizeKm = 1.0
): GeoJSON.FeatureCollection<GeoJSON.Polygon> {
  const n = grid.length;
  const radius = Math.floor(n / 2);
  const cosLat = Math.max(0.1, Math.cos((centerLat * Math.PI) / 180));
  const dLat = (cellSizeKm / 111.32) * 0.48;
  const dLon = (cellSizeKm / (111.32 * cosLat)) * 0.48;

  const features: GeoJSON.Feature<GeoJSON.Polygon>[] = [];
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const val = grid[y][x];
      if (val < threshold) continue;
      const dxKm = (x - radius) * cellSizeKm;
      const dyKm = (y - radius) * cellSizeKm;
      const lat = centerLat + dyKm / 111.32;
      const lon = centerLon + dxKm / (111.32 * cosLat);
      features.push({
        type: "Feature",
        properties: { val },
        geometry: {
          type: "Polygon",
          coordinates: [
            [
              [lon - dLon, lat - dLat],
              [lon + dLon, lat - dLat],
              [lon + dLon, lat + dLat],
              [lon - dLon, lat + dLat],
              [lon - dLon, lat - dLat],
            ],
          ],
        },
      });
    }
  }
  return { type: "FeatureCollection", features };
}

function buildWindLineGeoJSON(
  centerLat: number,
  centerLon: number,
  ux: number,
  uy: number
): GeoJSON.FeatureCollection<GeoJSON.LineString> {
  const speed = Math.hypot(ux, uy);
  if (speed < 0.5) {
    return { type: "FeatureCollection", features: [] };
  }
  const cosLat = Math.max(0.1, Math.cos((centerLat * Math.PI) / 180));
  const lenKm = Math.min(9.5, Math.max(3.5, speed * 0.28));
  const nx = ux / speed;
  const ny = uy / speed;
  const endLat = centerLat + (ny * lenKm) / 111.32;
  const endLon = centerLon + (nx * lenKm) / (111.32 * cosLat);

  // Arrowhead wings
  const headKm = 1.4;
  const leftX = nx * Math.cos(2.55) - ny * Math.sin(2.55);
  const leftY = nx * Math.sin(2.55) + ny * Math.cos(2.55);
  const rightX = nx * Math.cos(-2.55) - ny * Math.sin(-2.55);
  const rightY = nx * Math.sin(-2.55) + ny * Math.cos(-2.55);

  const lLat = endLat + (leftY * headKm) / 111.32;
  const lLon = endLon + (leftX * headKm) / (111.32 * cosLat);
  const rLat = endLat + (rightY * headKm) / 111.32;
  const rLon = endLon + (rightX * headKm) / (111.32 * cosLat);

  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: { speed },
        geometry: {
          type: "LineString",
          coordinates: [
            [centerLon, centerLat],
            [endLon, endLat],
          ],
        },
      },
      {
        type: "Feature",
        properties: { speed },
        geometry: {
          type: "LineString",
          coordinates: [
            [lLon, lLat],
            [endLon, endLat],
            [rLon, rLat],
          ],
        },
      },
    ],
  };
}

export default function FireMap({
  liveForecasts,
  verifiedRounds,
  mapMode,
  selectedLive,
  selectedAudit,
  activeProbGrid,
  auditReveal,
  onSelectLive,
  onSelectAudit,
}: FireMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const markersRef = useRef<maplibregl.Marker[]>([]);
  const styleReadyRef = useRef(false);

  const activeItem = mapMode === "live" ? selectedLive : selectedAudit;

  const layersData = useMemo(() => {
    if (!activeItem) return null;
    const probGrid = activeProbGrid || activeItem.consensus_prob_grid;
    const probFC = buildGridGeoJSON(activeItem.center_lat, activeItem.center_lon, probGrid, 0.035);
    const t0FC = buildGridGeoJSON(activeItem.center_lat, activeItem.center_lon, activeItem.fire_grid_t0, 0.5);
    const t1FC =
      mapMode === "audit" && selectedAudit
        ? buildGridGeoJSON(selectedAudit.center_lat, selectedAudit.center_lon, selectedAudit.ground_truth_grid_t1, 0.5)
        : ({ type: "FeatureCollection", features: [] } as GeoJSON.FeatureCollection<GeoJSON.Polygon>);
    const windFC = buildWindLineGeoJSON(
      activeItem.center_lat,
      activeItem.center_lon,
      activeItem.weather.ux,
      activeItem.weather.uy
    );
    return { probFC, t0FC, t1FC, windFC };
  }, [activeItem, activeProbGrid, mapMode, selectedAudit]);

  // Initialize MapLibre GL once
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: {
        version: 8,
        sources: {
          "esri-sat": {
            type: "raster",
            tiles: [
              "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            ],
            tileSize: 256,
            attribution: "Satellite © Esri · Fire Data © NASA LANCE FIRMS · Weather © Open-Meteo",
          },
          "esri-labels": {
            type: "raster",
            tiles: [
              "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
            ],
            tileSize: 256,
          },
        },
        layers: [
          {
            id: "satellite-bg",
            type: "raster",
            source: "esri-sat",
            paint: {
              "raster-brightness-max": 0.62,
              "raster-contrast": 0.22,
              "raster-saturation": -0.25,
            },
          },
          {
            id: "labels-overlay",
            type: "raster",
            source: "esri-labels",
            paint: { "raster-opacity": 0.78 },
          },
        ],
      },
      center: [133.5, -28.0],
      zoom: 4.1,
      pitch: 36,
      bearing: -6,
      attributionControl: false,
    });

    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "bottom-left");
    map.addControl(new maplibregl.AttributionControl({ compact: true }), "bottom-right");

    map.on("load", () => {
      styleReadyRef.current = true;

      const emptyFC: GeoJSON.FeatureCollection = { type: "FeatureCollection", features: [] };

      map.addSource("prob-grid", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "prob-fill",
        type: "fill",
        source: "prob-grid",
        paint: {
          "fill-color": [
            "interpolate",
            ["linear"],
            ["get", "val"],
            0.035,
            "#facc15",
            0.12,
            "#f97316",
            0.28,
            "#ef4444",
            0.65,
            "#b91c1c",
          ],
          "fill-opacity": [
            "interpolate",
            ["linear"],
            ["get", "val"],
            0.035,
            0.18,
            0.25,
            0.52,
            0.8,
            0.78,
          ],
        },
      });
      map.addLayer({
        id: "prob-outline",
        type: "line",
        source: "prob-grid",
        paint: {
          "line-color": "#fb923c",
          "line-width": 0.6,
          "line-opacity": 0.35,
        },
      });

      map.addSource("t0-grid", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "t0-fill",
        type: "fill",
        source: "t0-grid",
        paint: {
          "fill-color": "#fde047",
          "fill-opacity": 0.72,
        },
      });
      map.addLayer({
        id: "t0-border",
        type: "line",
        source: "t0-grid",
        paint: {
          "line-color": "#fef08a",
          "line-width": 1.6,
        },
      });

      map.addSource("t1-truth", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "t1-truth-fill",
        type: "fill",
        source: "t1-truth",
        paint: {
          "fill-color": "#10b981",
          "fill-opacity": 0.42,
        },
      });
      map.addLayer({
        id: "t1-truth-border",
        type: "line",
        source: "t1-truth",
        paint: {
          "line-color": "#34d399",
          "line-width": 2.2,
        },
      });

      map.addSource("wind-line", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "wind-vector",
        type: "line",
        source: "wind-line",
        paint: {
          "line-color": "#38bdf8",
          "line-width": 3,
          "line-opacity": 0.92,
        },
      });
    });

    mapRef.current = map;

    return () => {
      markersRef.current.forEach((m) => m.remove());
      markersRef.current = [];
      map.remove();
      mapRef.current = null;
      styleReadyRef.current = false;
    };
  }, []);

  // Sync GeoJSON sources & opacity with selected fire + Time-Machine slider
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !layersData) return;

    const apply = () => {
      const probSrc = map.getSource("prob-grid") as maplibregl.GeoJSONSource | undefined;
      const t0Src = map.getSource("t0-grid") as maplibregl.GeoJSONSource | undefined;
      const t1Src = map.getSource("t1-truth") as maplibregl.GeoJSONSource | undefined;
      const windSrc = map.getSource("wind-line") as maplibregl.GeoJSONSource | undefined;
      if (!probSrc || !t0Src || !t1Src || !windSrc) return;

      probSrc.setData(layersData.probFC);
      t0Src.setData(layersData.t0FC);
      t1Src.setData(layersData.t1FC);
      windSrc.setData(layersData.windFC);

      const truthAlpha = mapMode === "audit" ? (auditReveal / 100) * 0.52 : 0;
      const truthLineAlpha = mapMode === "audit" ? Math.min(1, auditReveal / 40) : 0;
      map.setPaintProperty("t1-truth-fill", "fill-opacity", truthAlpha);
      map.setPaintProperty("t1-truth-border", "line-opacity", truthLineAlpha);
    };

    if (styleReadyRef.current) {
      apply();
    } else {
      map.once("load", apply);
    }
  }, [layersData, mapMode, auditReveal]);

  // Smooth flyTo when selected fire changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !activeItem) return;
    map.flyTo({
      center: [activeItem.center_lon, activeItem.center_lat],
      zoom: 10.6,
      pitch: 46,
      bearing: -10,
      duration: 1200,
      essential: true,
    });
  }, [activeItem?.center_lat, activeItem?.center_lon]);

  // Render clickable glowing fire-cluster markers across Australia
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    markersRef.current.forEach((m) => m.remove());
    markersRef.current = [];

    const items = mapMode === "live" ? liveForecasts : verifiedRounds.filter((r) => !r.voided).slice(0, 10);

    items.forEach((item) => {
      const isSelected =
        mapMode === "live"
          ? selectedLive?.cluster_id === item.cluster_id
          : selectedAudit?.round_id === (item as VerifiedRound).round_id;

      const el = document.createElement("button");
      el.type = "button";
      el.className = `group flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-semibold tracking-tight shadow-lg backdrop-blur-md transition-all cursor-pointer ${
        isSelected
          ? "border-orange-400 bg-orange-500/30 text-orange-50 ring-2 ring-orange-400/50 scale-105"
          : "border-orange-500/40 bg-zinc-950/85 text-zinc-100 hover:border-orange-400 hover:bg-orange-500/20"
      }`;

      const dot = document.createElement("span");
      dot.className = `h-2 w-2 rounded-full ember-pulse ${
        mapMode === "audit" ? "bg-emerald-400" : "bg-orange-400"
      }`;

      const label = document.createElement("span");
      label.textContent =
        mapMode === "live"
          ? `${item.region.split(" ")[0]} · ${(item as LiveForecast).max_frp.toFixed(0)} MW`
          : `${item.region.split(" ")[0]} · +${Math.round((item as VerifiedRound).consensus_skill_vs_static * 100)}% Skill`;

      el.appendChild(dot);
      el.appendChild(label);

      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (mapMode === "live") {
          onSelectLive(item as LiveForecast);
        } else {
          onSelectAudit(item as VerifiedRound);
        }
      });

      const marker = new maplibregl.Marker({ element: el, anchor: "bottom" })
        .setLngLat([item.center_lon, item.center_lat])
        .addTo(map);
      markersRef.current.push(marker);
    });
  }, [liveForecasts, verifiedRounds, mapMode, selectedLive, selectedAudit, onSelectLive, onSelectAudit]);

  const handleResetOverview = () => {
    mapRef.current?.flyTo({
      center: [133.5, -28.0],
      zoom: 4.1,
      pitch: 32,
      bearing: 0,
      duration: 1000,
    });
  };

  return (
    <div className="relative h-full w-full overflow-hidden rounded-2xl border border-zinc-800/90 bg-zinc-950">
      <div ref={containerRef} className="h-full w-full" />

      {/* Top-Left Map Controls & Legend */}
      <div className="pointer-events-none absolute left-3 top-3 flex flex-col gap-2">
        <div className="pointer-events-auto flex items-center gap-2">
          <button
            type="button"
            onClick={handleResetOverview}
            className="rounded-lg border border-zinc-700/80 bg-zinc-950/85 px-3 py-1.5 text-xs font-medium text-zinc-200 backdrop-blur-md transition hover:border-orange-400/70 hover:text-white cursor-pointer"
          >
            Australia Overview
          </button>
          {activeItem && (
            <div className="rounded-lg border border-zinc-800 bg-zinc-950/85 px-3 py-1.5 text-xs text-zinc-300 backdrop-blur-md">
              <span className="font-semibold text-orange-300">{activeItem.region}</span> ·{" "}
              <span className="font-mono text-[11px] text-zinc-400">
                {activeItem.center_lat.toFixed(3)}, {activeItem.center_lon.toFixed(3)}
              </span>
            </div>
          )}
        </div>

        <div className="pointer-events-auto flex flex-wrap items-center gap-3 rounded-lg border border-zinc-800/90 bg-zinc-950/80 px-3 py-1.5 text-[11px] text-zinc-300 backdrop-blur-md">
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs border border-yellow-200 bg-yellow-300/80" />
            Active VIIRS (T0)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs bg-gradient-to-r from-orange-500 to-red-600" />
            12h Spread Forecast
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-0.5 w-3.5 bg-sky-400" />
            Wind Vector
          </span>
          {mapMode === "audit" && (
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-xs border border-emerald-400 bg-emerald-500/45" />
              Actual NASA Pass (T+12h)
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
