"use client";

import { useEffect, useMemo, useRef, useState } from "react";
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

interface InspectedCell {
  lat: number;
  lon: number;
  distKm: number;
  compass: string;
  probPct: number;
  burningNow: boolean;
  burnedAtT1: boolean;
  exactNasa: boolean;
}

function googleMapsSatelliteUrl(lat: number, lon: number): string {
  return `https://maps.google.com/?q=${lat.toFixed(5)},${lon.toFixed(5)}&ll=${lat.toFixed(5)},${lon.toFixed(5)}&t=k&z=15`;
}

function offsetCompass(dxKm: number, dyKm: number): string {
  if (Math.hypot(dxKm, dyKm) < 0.25) return "CENTER";
  const brng = ((Math.atan2(dxKm, dyKm) * 180) / Math.PI + 360) % 360;
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  return dirs[Math.floor(((brng + 22.5) % 360) / 45)];
}

function shortPlaceLabel(item: LiveForecast | VerifiedRound): string {
  const raw = item.location_name || item.region;
  const idx = raw.indexOf(" (");
  if (idx > 0) return raw.slice(0, idx);
  return raw.length > 24 ? `${raw.slice(0, 22)}…` : raw;
}

function buildGridGeoJSON(
  centerLat: number,
  centerLon: number,
  grid: number[][],
  threshold: number,
  probGrid?: number[][] | null,
  t0Grid?: number[][] | null,
  t1Grid?: number[][] | null,
  t0Anchors?: Record<string, [number, number]> | null,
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
      const distKm = Math.hypot(dxKm, dyKm);
      const probVal = probGrid?.[y]?.[x] ?? val;
      const t0Burning = (t0Grid?.[y]?.[x] ?? 0) >= 0.5;
      const t1Burned = (t1Grid?.[y]?.[x] ?? 0) >= 0.5;
      const anchor = t0Burning ? t0Anchors?.[`${x},${y}`] : undefined;
      const pinLat = anchor ? anchor[0] : lat;
      const pinLon = anchor ? anchor[1] : lon;

      features.push({
        type: "Feature",
        properties: {
          val,
          cell_lat: Number(pinLat.toFixed(5)),
          cell_lon: Number(pinLon.toFixed(5)),
          dist_km: Number(distKm.toFixed(1)),
          compass: offsetCompass(dxKm, dyKm),
          prob_pct: Number((probVal * 100).toFixed(1)),
          t0_burning: t0Burning ? 1 : 0,
          t1_burned: t1Burned ? 1 : 0,
          exact_nasa: anchor ? 1 : 0,
        },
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

function buildAnchorPointsGeoJSON(
  t0Anchors?: Record<string, [number, number]> | null
): GeoJSON.FeatureCollection<GeoJSON.Point> {
  if (!t0Anchors) {
    return { type: "FeatureCollection", features: [] };
  }
  const features: GeoJSON.Feature<GeoJSON.Point>[] = Object.values(t0Anchors).map(([lat, lon]) => ({
    type: "Feature",
    properties: { lat, lon },
    geometry: {
      type: "Point",
      coordinates: [lon, lat],
    },
  }));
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
  const [inspectedCell, setInspectedCell] = useState<InspectedCell | null>(null);

  const activeItem = mapMode === "live" ? selectedLive : selectedAudit;

  const layersData = useMemo(() => {
    if (!activeItem) return null;
    const probGrid = activeProbGrid || activeItem.consensus_prob_grid;
    const t0Grid = activeItem.fire_grid_t0;
    const t1Grid = mapMode === "audit" && selectedAudit ? selectedAudit.ground_truth_grid_t1 : null;
    const t0Anchors = activeItem.t0_anchors || null;

    const probFC = buildGridGeoJSON(
      activeItem.center_lat,
      activeItem.center_lon,
      probGrid,
      0.035,
      probGrid,
      t0Grid,
      t1Grid,
      t0Anchors
    );
    const t0FC = buildGridGeoJSON(
      activeItem.center_lat,
      activeItem.center_lon,
      t0Grid,
      0.5,
      probGrid,
      t0Grid,
      t1Grid,
      t0Anchors
    );
    const t1FC = t1Grid
      ? buildGridGeoJSON(
          activeItem.center_lat,
          activeItem.center_lon,
          t1Grid,
          0.5,
          probGrid,
          t0Grid,
          t1Grid,
          t0Anchors
        )
      : ({ type: "FeatureCollection", features: [] } as GeoJSON.FeatureCollection<GeoJSON.Polygon>);
    const windFC = buildWindLineGeoJSON(
      activeItem.center_lat,
      activeItem.center_lon,
      activeItem.weather.ux,
      activeItem.weather.uy
    );
    const t0PointsFC = buildAnchorPointsGeoJSON(t0Anchors);
    return { probFC, t0FC, t1FC, windFC, t0PointsFC };
  }, [activeItem, activeProbGrid, mapMode, selectedAudit]);

  // Clear cell popup when switching fire cluster or mode
  useEffect(() => {
    setInspectedCell(null);
  }, [activeItem?.cluster_id, mapMode]);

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
            attribution: "Satellite & Places © Esri · Fire Data © NASA LANCE FIRMS · Weather © Open-Meteo",
          },
          "esri-roads": {
            type: "raster",
            tiles: [
              "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}",
            ],
            tileSize: 256,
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
              "raster-brightness-max": 0.66,
              "raster-contrast": 0.18,
              "raster-saturation": -0.2,
            },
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
            0.22,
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
          "line-width": 0.65,
          "line-opacity": 0.38,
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

      // Add roads & town place labels ABOVE fire polygons so towns and highways stay legible
      map.addLayer({
        id: "roads-overlay",
        type: "raster",
        source: "esri-roads",
        paint: { "raster-opacity": 0.45 },
      });
      map.addLayer({
        id: "labels-overlay",
        type: "raster",
        source: "esri-labels",
        paint: { "raster-opacity": 0.92 },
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

      map.addSource("t0-points", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "t0-pinpoints",
        type: "circle",
        source: "t0-points",
        paint: {
          "circle-radius": 4,
          "circle-color": "#fff7ed",
          "circle-stroke-color": "#ef4444",
          "circle-stroke-width": 2,
          "circle-opacity": 0.95,
        },
      });

      // Interactive cell inspection on tap/click
      const interactiveLayers = ["t0-fill", "t1-truth-fill", "prob-fill"];
      map.on("click", (e) => {
        const feats = map.queryRenderedFeatures(e.point, { layers: interactiveLayers });
        if (!feats.length) {
          setInspectedCell(null);
          return;
        }
        const p = feats[0].properties as Record<string, string | number>;
        setInspectedCell({
          lat: Number(p.cell_lat),
          lon: Number(p.cell_lon),
          distKm: Number(p.dist_km),
          compass: String(p.compass || "CENTER"),
          probPct: Number(p.prob_pct),
          burningNow: Number(p.t0_burning) === 1,
          burnedAtT1: Number(p.t1_burned) === 1,
          exactNasa: Number(p.exact_nasa) === 1,
        });
      });

      interactiveLayers.forEach((layerId) => {
        map.on("mouseenter", layerId, () => {
          map.getCanvas().style.cursor = "pointer";
        });
        map.on("mouseleave", layerId, () => {
          map.getCanvas().style.cursor = "";
        });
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
      const ptsSrc = map.getSource("t0-points") as maplibregl.GeoJSONSource | undefined;
      if (!probSrc || !t0Src || !t1Src || !windSrc || !ptsSrc) return;

      probSrc.setData(layersData.probFC);
      t0Src.setData(layersData.t0FC);
      t1Src.setData(layersData.t1FC);
      windSrc.setData(layersData.windFC);
      ptsSrc.setData(layersData.t0PointsFC);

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
      zoom: 10.4,
      pitch: 44,
      bearing: -8,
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

      const place = shortPlaceLabel(item);
      const label = document.createElement("span");
      label.textContent =
        mapMode === "live"
          ? `${place} · ${(item as LiveForecast).max_frp.toFixed(0)} MW`
          : `${place} · +${Math.round((item as VerifiedRound).consensus_skill_vs_static * 100)}%`;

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

  const handleContextZoom = () => {
    if (!activeItem) return;
    mapRef.current?.flyTo({
      center: [activeItem.center_lon, activeItem.center_lat],
      zoom: 7.4,
      pitch: 15,
      bearing: 0,
      duration: 900,
    });
  };

  const handleFireZoom = () => {
    if (!activeItem) return;
    mapRef.current?.flyTo({
      center: [activeItem.center_lon, activeItem.center_lat],
      zoom: 10.6,
      pitch: 44,
      bearing: -8,
      duration: 900,
    });
  };

  return (
    <div className="relative h-full w-full overflow-hidden rounded-2xl border border-zinc-800/90 bg-zinc-950">
      <div ref={containerRef} className="h-full w-full" />

      {/* Top-Left Map Controls & Legend */}
      <div className="pointer-events-none absolute left-3 right-3 top-3 flex flex-col gap-2">
        <div className="pointer-events-auto flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleResetOverview}
            className="rounded-lg border border-zinc-700/80 bg-zinc-950/85 px-2.5 py-1.5 text-xs font-medium text-zinc-200 backdrop-blur-md transition hover:border-orange-400/70 hover:text-white cursor-pointer"
          >
            Australia
          </button>
          {activeItem && (
            <>
              <button
                type="button"
                onClick={handleContextZoom}
                className="rounded-lg border border-zinc-700/80 bg-zinc-950/85 px-2.5 py-1.5 text-xs font-medium text-zinc-200 backdrop-blur-md transition hover:border-sky-400/70 hover:text-white cursor-pointer"
              >
                Nearby Towns
              </button>
              <button
                type="button"
                onClick={handleFireZoom}
                className="rounded-lg border border-zinc-700/80 bg-zinc-950/85 px-2.5 py-1.5 text-xs font-medium text-zinc-200 backdrop-blur-md transition hover:border-orange-400/70 hover:text-white cursor-pointer"
              >
                1 km Grid
              </button>
              <a
                href={googleMapsSatelliteUrl(
                  (activeItem as LiveForecast).hotspot_lat ?? activeItem.center_lat,
                  (activeItem as LiveForecast).hotspot_lon ?? activeItem.center_lon
                )}
                target="_blank"
                rel="noopener noreferrer"
                className="rounded-lg border border-zinc-800 bg-zinc-950/90 px-3 py-1.5 text-xs text-zinc-200 backdrop-blur-md transition hover:border-orange-400/70"
                title="Open exact NASA fire hotspot in Google Maps Satellite view"
              >
                <span className="font-semibold text-orange-300">
                  {activeItem.location_name || activeItem.region}
                </span>
                <span className="ml-2 font-mono text-[10px] text-sky-300 underline decoration-sky-400/60">
                  Maps ↗
                </span>
              </a>
            </>
          )}
        </div>

        <div className="pointer-events-auto flex w-fit flex-wrap items-center gap-3 rounded-lg border border-zinc-800/90 bg-zinc-950/80 px-3 py-1.5 text-[11px] text-zinc-300 backdrop-blur-md">
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full border-2 border-red-500 bg-orange-50" />
            Exact NASA Pixel
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs border border-yellow-200 bg-yellow-300/80" />
            Active Cell (T0)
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
          <span className="hidden text-[10px] text-zinc-400 sm:inline">· Tap any 1 km cell for details</span>
        </div>
      </div>

      {/* Interactive Cell Inspector Card (opens on tapping any 1 km square) */}
      {inspectedCell && activeItem && (
        <div className="pointer-events-auto absolute bottom-3 left-14 right-3 z-20 max-w-sm rounded-xl border border-orange-500/40 bg-zinc-950/95 p-3 text-xs shadow-2xl backdrop-blur-xl sm:left-auto sm:right-3">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="flex flex-wrap items-center gap-1.5">
                {inspectedCell.burningNow ? (
                  <span className="rounded bg-yellow-400/20 px-1.5 py-0.5 text-[10px] font-bold text-yellow-300">
                    BURNING NOW (NASA VIIRS)
                  </span>
                ) : (
                  <span className="rounded bg-orange-500/20 px-1.5 py-0.5 text-[10px] font-bold text-orange-300">
                    12H SPREAD FORECAST: {inspectedCell.probPct.toFixed(1)}%
                  </span>
                )}
                {mapMode === "audit" && inspectedCell.burnedAtT1 && (
                  <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-bold text-emerald-300">
                    CONFIRMED BURNED (T+12H)
                  </span>
                )}
              </div>
              <div className="mt-1 font-semibold text-zinc-100">
                {activeItem.location_name || activeItem.region}
              </div>
            </div>
            <button
              type="button"
              onClick={() => setInspectedCell(null)}
              className="rounded px-1.5 py-0.5 text-zinc-400 hover:bg-zinc-800 hover:text-white cursor-pointer"
              aria-label="Close cell details"
            >
              ✕
            </button>
          </div>
          <p className="mt-1.5 text-[11px] text-zinc-400">
            {inspectedCell.distKm < 0.25
              ? "Center of active satellite hotspot · 1 km × 1 km cell"
              : `${inspectedCell.distKm.toFixed(1)} km ${inspectedCell.compass} of active fire center · 1 km × 1 km cell`}
            {inspectedCell.burningNow && ` · 12h persistence/spread prob: ${inspectedCell.probPct.toFixed(1)}%`}
          </p>
          <div className="mt-2 flex items-center justify-between gap-2 border-t border-zinc-800 pt-2">
            <div>
              <div className="font-mono text-[10px] text-zinc-300">
                {inspectedCell.lat.toFixed(5)}, {inspectedCell.lon.toFixed(5)}
              </div>
              <div className="text-[9px] text-zinc-500">
                {inspectedCell.exactNasa ? "Exact raw NASA VIIRS pixel" : "1 km grid cell center"}
              </div>
            </div>
            <a
              href={googleMapsSatelliteUrl(inspectedCell.lat, inspectedCell.lon)}
              target="_blank"
              rel="noopener noreferrer"
              className="rounded-md bg-orange-500/20 px-2.5 py-1 text-[11px] font-semibold text-orange-300 transition hover:bg-orange-500/35"
            >
              Google Maps Satellite ↗
            </a>
          </div>
        </div>
      )}
    </div>
  );
}
