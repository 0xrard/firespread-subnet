"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { ExternalLink, Info, X } from "lucide-react";
import maplibregl from "maplibre-gl";
import { buildSmoothContourGeoJSON } from "@/lib/contours";
import type { LiveForecast, VerifiedRound } from "@/lib/types";

interface FireMapProps {
  liveForecasts: LiveForecast[];
  verifiedRounds: VerifiedRound[];
  mapMode: "live" | "audit";
  visualStyle: "smooth" | "grid";
  onToggleVisualStyle: (style: "smooth" | "grid") => void;
  selectedLive: LiveForecast | null;
  selectedAudit: VerifiedRound | null;
  fireSheetOpen: boolean;
  focusTrigger?: number;
  activeProbGrid: number[][] | null;
  auditReveal: number; // 0 = AI prediction before, 100 = full actual NASA fire 12h later
  onSelectLive: (item: LiveForecast) => void;
  onSelectAudit: (item: VerifiedRound) => void;
  onDismissSheet?: () => void;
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

export function googleMapsSatelliteUrl(lat: number, lon: number): string {
  return `https://maps.google.com/?q=${lat.toFixed(5)},${lon.toFixed(5)}&ll=${lat.toFixed(5)},${lon.toFixed(5)}&t=k&z=15`;
}

function offsetCompass(dxKm: number, dyKm: number): string {
  if (Math.hypot(dxKm, dyKm) < 0.25) return "CENTER";
  const brng = ((Math.atan2(dxKm, dyKm) * 180) / Math.PI + 360) % 360;
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  return dirs[Math.floor(((brng + 22.5) % 360) / 45)];
}

export function shortPlaceLabel(item: LiveForecast | VerifiedRound): string {
  const raw = item.location_name || item.region;
  const idx = raw.indexOf(" (");
  if (idx > 0) return raw.slice(0, idx);
  return raw.length > 22 ? `${raw.slice(0, 20)}…` : raw;
}

function formatMapUpdatedAgo(iso: string): string {
  const diffMin = Math.max(1, Math.round((Date.now() - new Date(iso).getTime()) / 60000));
  if (diffMin < 60) return `Updated ${diffMin} minutes ago`;
  const hrs = Math.round(diffMin / 60);
  if (hrs === 1) return "Updated 1 hour ago";
  if (hrs < 24) return `Updated ${hrs} hours ago`;
  const days = Math.round(hrs / 24);
  return days === 1 ? "Updated 1 day ago" : `Updated ${days} days ago`;
}

function fireSeverityTitle(level?: LiveForecast["risk_level"]): string {
  if (level === "EXTREME") return "Severe fire";
  if (level === "HIGH") return "Active fire";
  return "Localized fire";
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
  const lenKm = Math.min(9.0, Math.max(3.5, speed * 0.28));
  const nx = ux / speed;
  const ny = uy / speed;
  const endLat = centerLat + (ny * lenKm) / 111.32;
  const endLon = centerLon + (nx * lenKm) / (111.32 * cosLat);

  const headKm = 1.3;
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
  visualStyle,
  onToggleVisualStyle,
  selectedLive,
  selectedAudit,
  fireSheetOpen,
  focusTrigger = 0,
  activeProbGrid,
  auditReveal,
  onSelectLive,
  onSelectAudit,
  onDismissSheet,
}: FireMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const markersRef = useRef<maplibregl.Marker[]>([]);
  const styleReadyRef = useRef(false);
  const onDismissSheetRef = useRef(onDismissSheet);
  onDismissSheetRef.current = onDismissSheet;
  const [inspectedCell, setInspectedCell] = useState<InspectedCell | null>(null);
  const [showAttribution, setShowAttribution] = useState(false);
  const [viewMode, setViewMode] = useState<"fire" | "region" | "australia">("australia");

  const activeItem = mapMode === "live" ? selectedLive : selectedAudit;

  const layersData = useMemo(() => {
    if (!activeItem) return null;
    const probGrid = activeProbGrid || activeItem.consensus_prob_grid;
    const t0Grid = activeItem.fire_grid_t0;
    const t1Grid = mapMode === "audit" && selectedAudit ? selectedAudit.ground_truth_grid_t1 : null;
    const t0Anchors = activeItem.t0_anchors || null;

    // 1. Exact 1 km grid polygons (used for Grid mode & invisible tap hit-testing in Smooth mode)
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

    // 2. Smooth organic Google-Maps-style contour polygons (Marching Squares + Chaikin smoothing)
    const smoothOuterFC = buildSmoothContourGeoJSON(
      activeItem.center_lat,
      activeItem.center_lon,
      probGrid,
      0.042,
      { scale: 3, blurPasses: 2 }
    );
    const smoothCoreFC = buildSmoothContourGeoJSON(
      activeItem.center_lat,
      activeItem.center_lon,
      probGrid,
      0.16,
      { scale: 3, blurPasses: 2 }
    );
    const smoothT0FC = buildSmoothContourGeoJSON(
      activeItem.center_lat,
      activeItem.center_lon,
      t0Grid,
      0.26,
      { scale: 3, blurPasses: 2 }
    );
    const smoothT1FC = t1Grid
      ? buildSmoothContourGeoJSON(activeItem.center_lat, activeItem.center_lon, t1Grid, 0.26, {
          scale: 3,
          blurPasses: 2,
        })
      : ({ type: "FeatureCollection", features: [] } as GeoJSON.FeatureCollection<GeoJSON.Polygon>);

    const windFC = buildWindLineGeoJSON(
      activeItem.center_lat,
      activeItem.center_lon,
      activeItem.weather.ux,
      activeItem.weather.uy
    );
    const t0PointsFC = buildAnchorPointsGeoJSON(t0Anchors);

    return {
      probFC,
      t0FC,
      t1FC,
      smoothOuterFC,
      smoothCoreFC,
      smoothT0FC,
      smoothT1FC,
      windFC,
      t0PointsFC,
    };
  }, [activeItem, activeProbGrid, mapMode, selectedAudit]);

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
            attribution: "Satellite © Esri · Fire © NASA FIRMS · Weather © Open-Meteo",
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
              "raster-brightness-max": 0.72,
              "raster-contrast": 0.14,
              "raster-saturation": -0.12,
            },
          },
        ],
      },
      center: [133.5, -27.5],
      zoom: 3.6,
      pitch: 0,
      bearing: 0,
      attributionControl: false,
    });

    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");

    map.on("load", () => {
      styleReadyRef.current = true;
      const isMobile = typeof window !== "undefined" && window.innerWidth < 640;
      map.fitBounds(
        [
          [112.0, -44.2],
          [154.8, -10.2],
        ],
        {
          padding: isMobile
            ? { top: 52, bottom: 52, left: 10, right: 10 }
            : { top: 56, bottom: 52, left: 16, right: 44 },
          pitch: 0,
          bearing: 0,
          duration: 0,
        }
      );
      const emptyFC: GeoJSON.FeatureCollection = { type: "FeatureCollection", features: [] };

      // --- SMOOTH ORGANIC CONTOUR LAYERS (Google Maps Wildfire Aesthetic) ---
      map.addSource("smooth-outer", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "smooth-outer-fill",
        type: "fill",
        source: "smooth-outer",
        paint: {
          "fill-color": "#ea580c",
          "fill-opacity": 0.28,
        },
      });
      map.addLayer({
        id: "smooth-outer-line",
        type: "line",
        source: "smooth-outer",
        paint: {
          "line-color": "#fbbf24",
          "line-width": 2,
          "line-dasharray": [2.2, 2.2],
          "line-opacity": 0.88,
        },
      });

      map.addSource("smooth-core", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "smooth-core-fill",
        type: "fill",
        source: "smooth-core",
        paint: {
          "fill-color": "#dc2626",
          "fill-opacity": 0.36,
        },
      });

      map.addSource("smooth-t0", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "smooth-t0-fill",
        type: "fill",
        source: "smooth-t0",
        paint: {
          "fill-color": "#ef4444",
          "fill-opacity": 0.44,
        },
      });
      map.addLayer({
        id: "smooth-t0-line",
        type: "line",
        source: "smooth-t0",
        paint: {
          "line-color": "#fde047",
          "line-width": 2.2,
          "line-dasharray": [1.8, 1.8],
          "line-opacity": 0.95,
        },
      });

      map.addSource("smooth-t1", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "smooth-t1-fill",
        type: "fill",
        source: "smooth-t1",
        paint: {
          "fill-color": "#10b981",
          "fill-opacity": 0.42,
        },
      });
      map.addLayer({
        id: "smooth-t1-line",
        type: "line",
        source: "smooth-t1",
        paint: {
          "line-color": "#34d399",
          "line-width": 2.4,
          "line-opacity": 0.95,
        },
      });

      // --- 1 KM GRID LAYERS (Technical mode + invisible tap hit-test layer in Smooth mode) ---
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
          "fill-opacity": 0.001,
        },
      });
      map.addLayer({
        id: "prob-outline",
        type: "line",
        source: "prob-grid",
        paint: {
          "line-color": "#fb923c",
          "line-width": 0.65,
          "line-opacity": 0,
        },
      });

      map.addSource("t0-grid", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "t0-fill",
        type: "fill",
        source: "t0-grid",
        paint: {
          "fill-color": "#fde047",
          "fill-opacity": 0.001,
        },
      });
      map.addLayer({
        id: "t0-border",
        type: "line",
        source: "t0-grid",
        paint: {
          "line-color": "#fef08a",
          "line-width": 1.6,
          "line-opacity": 0,
        },
      });

      map.addSource("t1-truth", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "t1-truth-fill",
        type: "fill",
        source: "t1-truth",
        paint: {
          "fill-color": "#10b981",
          "fill-opacity": 0,
        },
      });
      map.addLayer({
        id: "t1-truth-border",
        type: "line",
        source: "t1-truth",
        paint: {
          "line-color": "#34d399",
          "line-width": 2.2,
          "line-opacity": 0,
        },
      });

      // Roads & place names sit ABOVE fire zones so town names stay readable
      map.addLayer({
        id: "roads-overlay",
        type: "raster",
        source: "esri-roads",
        paint: { "raster-opacity": 0.4 },
      });
      map.addLayer({
        id: "labels-overlay",
        type: "raster",
        source: "esri-labels",
        paint: { "raster-opacity": 0.92 },
      });

      // Wind direction arrow
      map.addSource("wind-line", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "wind-vector",
        type: "line",
        source: "wind-line",
        paint: {
          "line-color": "#38bdf8",
          "line-width": 2.8,
          "line-opacity": 0.9,
        },
      });

      // Exact NASA VIIRS pixel pinpoints
      map.addSource("t0-points", { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "t0-pinpoints",
        type: "circle",
        source: "t0-points",
        paint: {
          "circle-radius": 3.5,
          "circle-color": "#fff7ed",
          "circle-stroke-color": "#ef4444",
          "circle-stroke-width": 1.8,
          "circle-opacity": 0.9,
        },
      });

      // Auto-dismiss fire bottom sheet whenever user drags or taps the map
      map.on("dragstart", () => {
        setShowAttribution(false);
        onDismissSheetRef.current?.();
      });

      // Tap anywhere on the fire zone to inspect exact coordinates & risk
      const interactiveLayers = ["t0-fill", "t1-truth-fill", "prob-fill"];
      map.on("click", (e) => {
        setShowAttribution(false);
        onDismissSheetRef.current?.();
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

  // Sync GeoJSON sources & visual style (Smooth Organic vs 1 km Grid) + Audit Slider
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !layersData) return;

    const apply = () => {
      const setSrc = (id: string, data: GeoJSON.GeoJSON) => {
        const s = map.getSource(id) as maplibregl.GeoJSONSource | undefined;
        s?.setData(data);
      };

      setSrc("prob-grid", layersData.probFC);
      setSrc("t0-grid", layersData.t0FC);
      setSrc("t1-truth", layersData.t1FC);
      setSrc("smooth-outer", layersData.smoothOuterFC);
      setSrc("smooth-core", layersData.smoothCoreFC);
      setSrc("smooth-t0", layersData.smoothT0FC);
      setSrc("smooth-t1", layersData.smoothT1FC);
      setSrc("wind-line", layersData.windFC);
      setSrc("t0-points", layersData.t0PointsFC);

      const isSmooth = visualStyle === "smooth";
      const truthFactor = mapMode === "audit" ? auditReveal / 100 : 0;

      // Toggle smooth organic contours
      map.setPaintProperty("smooth-outer-fill", "fill-opacity", isSmooth ? 0.26 : 0);
      map.setPaintProperty("smooth-outer-line", "line-opacity", isSmooth ? 0.88 : 0);
      map.setPaintProperty("smooth-core-fill", "fill-opacity", isSmooth ? 0.36 : 0);
      map.setPaintProperty("smooth-t0-fill", "fill-opacity", isSmooth ? 0.42 : 0);
      map.setPaintProperty("smooth-t0-line", "line-opacity", isSmooth ? 0.92 : 0);
      map.setPaintProperty("smooth-t1-fill", "fill-opacity", isSmooth ? truthFactor * 0.48 : 0);
      map.setPaintProperty("smooth-t1-line", "line-opacity", isSmooth ? Math.min(1, truthFactor * 1.6) : 0);

      // Toggle 1 km grid layers (keep 0.001 fill-opacity in smooth mode for click hit-testing!)
      map.setPaintProperty(
        "prob-fill",
        "fill-opacity",
        isSmooth
          ? 0.001
          : ["interpolate", ["linear"], ["get", "val"], 0.035, 0.22, 0.25, 0.52, 0.8, 0.78]
      );
      map.setPaintProperty("prob-outline", "line-opacity", isSmooth ? 0 : 0.38);
      map.setPaintProperty("t0-fill", "fill-opacity", isSmooth ? 0.001 : 0.7);
      map.setPaintProperty("t0-border", "line-opacity", isSmooth ? 0 : 1);
      map.setPaintProperty("t1-truth-fill", "fill-opacity", isSmooth ? 0 : truthFactor * 0.52);
      map.setPaintProperty("t1-truth-border", "line-opacity", isSmooth ? 0 : Math.min(1, truthFactor * 1.6));
    };

    if (styleReadyRef.current) {
      apply();
    } else {
      map.once("load", apply);
    }
  }, [layersData, mapMode, visualStyle, auditReveal]);

  // Smooth flyTo ONLY after user explicitly selects a fire (keeps initial load at All Australia overview)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !activeItem || focusTrigger <= 0) return;
    setViewMode("fire");
    if (styleReadyRef.current && map.getLayer("roads-overlay")) {
      map.setPaintProperty("roads-overlay", "raster-opacity", 0.42);
      map.setPaintProperty("labels-overlay", "raster-opacity", 0.92);
    }
    map.flyTo({
      center: [activeItem.center_lon, activeItem.center_lat],
      zoom: 10.3,
      pitch: 28,
      bearing: 0,
      duration: 1000,
      essential: true,
    });
  }, [activeItem?.center_lat, activeItem?.center_lon, focusTrigger]);

  // Minimal clean fire markers across Australia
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
      const showGoogleStyleCallout = isSelected && fireSheetOpen;

      const el = document.createElement("button");
      el.type = "button";

      if (showGoogleStyleCallout && viewMode !== "australia") {
        // Exact Google Maps wildfire callout: circular flame icon + floating halo-outlined text
        el.className = "flex items-center gap-2 text-left cursor-pointer select-none";
        el.setAttribute("aria-label", item.location_name || item.region);

        const badge = document.createElement("span");
        badge.className =
          mapMode === "audit"
            ? "flex h-7 w-7 shrink-0 items-center justify-center rounded-full border-2 border-zinc-900 bg-emerald-100 shadow-lg"
            : "flex h-7 w-7 shrink-0 items-center justify-center rounded-full border-2 border-zinc-900 bg-rose-100 shadow-lg";
        badge.innerHTML =
          mapMode === "audit"
            ? `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" class="h-4 w-4 fill-emerald-700"><path d="M12 2L4 5v6.09c0 5.05 3.41 9.76 8 10.91 4.59-1.15 8-5.86 8-10.91V5l-8-3zm-1 14.5l-3.5-3.5 1.41-1.41L11 13.67l4.59-4.59L17 10.5 11 16.5z"/></svg>`
            : `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" class="h-4 w-4 fill-zinc-900"><path d="M13.5 0.67s0.74 2.65 0.74 4.8c0 2.06-1.35 3.73-3.41 3.73-2.07 0-3.63-1.67-3.63-3.73l0.03-0.36C5.21 7.51 4 10.62 4 14c0 4.42 3.58 8 8 8s8-3.58 8-8C20 8.61 17.41 3.8 13.5 0.67zM11.71 19c-1.78 0-3.22-1.4-3.22-3.14 0-1.62 1.05-2.76 2.81-3.12 1.77-0.36 3.6-1.21 4.62-2.58 0.39 1.29 0.59 2.65 0.59 4.04 0 2.65-2.15 4.8-4.8 4.8z"/></svg>`;

        const textWrap = document.createElement("div");
        textWrap.className = "leading-tight";
        textWrap.style.textShadow =
          "0 1px 3px rgba(0,0,0,0.95), 0 0 2px rgba(0,0,0,0.95), 1px 1px 0 rgba(0,0,0,0.9), -1px -1px 0 rgba(0,0,0,0.9)";

        const titleEl = document.createElement("div");
        titleEl.className = "text-xs font-bold text-white";
        titleEl.textContent =
          mapMode === "live"
            ? fireSeverityTitle((item as LiveForecast).risk_level)
            : "Verified by NASA";

        const sub1 = document.createElement("div");
        sub1.className = "text-[11px] font-medium text-zinc-100";
        sub1.textContent = mapMode === "live" ? "Estimated fire area" : "Actual NASA burn";

        const sub2 = document.createElement("div");
        sub2.className = "text-[11px] font-medium text-zinc-100";
        sub2.textContent = formatMapUpdatedAgo(
          mapMode === "live" ? item.t0_utc : (item as VerifiedRound).t1_utc
        );

        textWrap.appendChild(titleEl);
        textWrap.appendChild(sub1);
        textWrap.appendChild(sub2);
        el.appendChild(badge);
        el.appendChild(textWrap);
      } else if (viewMode === "australia") {
        // Outer MapLibre marker element stays transform-free so scaling NEVER shifts geographic coordinates!
        const placeName = item.location_name || item.region;
        el.title = placeName;
        el.setAttribute("aria-label", `Inspect fire near ${placeName}`);
        el.className = "group flex h-8 w-8 items-center justify-center cursor-pointer";

        const pin = document.createElement("span");
        pin.className = `flex h-7 w-7 items-center justify-center rounded-full border-2 shadow-lg transition-transform duration-150 group-hover:scale-115 ${
          mapMode === "audit"
            ? isSelected
              ? "border-white bg-emerald-500 text-zinc-950 scale-110"
              : "border-zinc-950 bg-emerald-400/95 text-zinc-950"
            : isSelected
            ? "border-white bg-red-600 text-white scale-110"
            : "border-zinc-950 bg-red-600/95 text-white"
        }`;
        pin.innerHTML =
          mapMode === "audit"
            ? `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" class="h-3.5 w-3.5 fill-current"><path d="M12 2L4 5v6.09c0 5.05 3.41 9.76 8 10.91 4.59-1.15 8-5.86 8-10.91V5l-8-3zm-1 14.5l-3.5-3.5 1.41-1.41L11 13.67l4.59-4.59L17 10.5 11 16.5z"/></svg>`
            : `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" class="h-3.5 w-3.5 fill-current"><path d="M13.5 0.67s0.74 2.65 0.74 4.8c0 2.06-1.35 3.73-3.41 3.73-2.07 0-3.63-1.67-3.63-3.73l0.03-0.36C5.21 7.51 4 10.62 4 14c0 4.42 3.58 8 8 8s8-3.58 8-8C20 8.61 17.41 3.8 13.5 0.67zM11.71 19c-1.78 0-3.22-1.4-3.22-3.14 0-1.62 1.05-2.76 2.81-3.12 1.77-0.36 3.6-1.21 4.62-2.58 0.39 1.29 0.59 2.65 0.59 4.04 0 2.65-2.15 4.8-4.8 4.8z"/></svg>`;
        el.appendChild(pin);
      } else {
        el.className = "group cursor-pointer";

        const pill = document.createElement("span");
        pill.className = `flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium shadow-md backdrop-blur-md transition-colors ${
          isSelected
            ? "border-white/70 bg-zinc-950/90 text-white"
            : "border-white/15 bg-zinc-950/75 text-zinc-200 group-hover:border-white/40 group-hover:text-white"
        }`;

        const dot = document.createElement("span");
        dot.className = `h-2 w-2 rounded-full ${
          mapMode === "audit" ? "bg-emerald-400" : "bg-red-500 ember-pulse"
        }`;

        const label = document.createElement("span");
        label.textContent = shortPlaceLabel(item);

        pill.appendChild(dot);
        pill.appendChild(label);
        el.appendChild(pill);
      }

      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        setViewMode("fire");
        if (styleReadyRef.current && map.getLayer("roads-overlay")) {
          map.setPaintProperty("roads-overlay", "raster-opacity", 0.42);
          map.setPaintProperty("labels-overlay", "raster-opacity", 0.92);
        }
        map.flyTo({
          center: [item.center_lon, item.center_lat],
          zoom: 10.3,
          pitch: 28,
          bearing: 0,
          duration: 900,
          essential: true,
        });
        if (mapMode === "live") {
          onSelectLive(item as LiveForecast);
        } else {
          onSelectAudit(item as VerifiedRound);
        }
      });

      const marker = new maplibregl.Marker({
        element: el,
        anchor:
          showGoogleStyleCallout && viewMode !== "australia"
            ? "left"
            : viewMode === "australia"
            ? "center"
            : "bottom",
        offset:
          showGoogleStyleCallout && viewMode !== "australia"
            ? [-14, 0]
            : viewMode === "australia"
            ? [0, 0]
            : isSelected
            ? [0, -26]
            : [0, -6],
      })
        .setLngLat([item.center_lon, item.center_lat])
        .addTo(map);
      markersRef.current.push(marker);
    });
  }, [
    liveForecasts,
    verifiedRounds,
    mapMode,
    viewMode,
    selectedLive,
    selectedAudit,
    fireSheetOpen,
    onSelectLive,
    onSelectAudit,
  ]);

  const handleResetOverview = () => {
    const map = mapRef.current;
    if (!map) return;
    setInspectedCell(null);
    onDismissSheetRef.current?.();
    setViewMode("australia");
    if (styleReadyRef.current && map.getLayer("roads-overlay")) {
      map.setPaintProperty("roads-overlay", "raster-opacity", 0.55);
      map.setPaintProperty("labels-overlay", "raster-opacity", 1.0);
    }
    // Fit the full Australian continent cleanly on both mobile and desktop screens
    map.fitBounds(
      [
        [112.0, -44.2],
        [154.8, -10.2],
      ],
      {
        padding:
          typeof window !== "undefined" && window.innerWidth < 640
            ? { top: 52, bottom: 52, left: 10, right: 10 }
            : { top: 56, bottom: 52, left: 16, right: 44 },
        pitch: 0,
        bearing: 0,
        duration: 900,
        essential: true,
      }
    );
  };

  const handleContextZoom = () => {
    const map = mapRef.current;
    if (!map || !activeItem) return;
    setInspectedCell(null);
    onDismissSheetRef.current?.();

    // If already zoomed out (Nearby Towns or All Australia), fly right back to the active fire contour
    if (viewMode !== "fire") {
      setViewMode("fire");
      if (styleReadyRef.current && map.getLayer("roads-overlay")) {
        map.setPaintProperty("roads-overlay", "raster-opacity", 0.42);
        map.setPaintProperty("labels-overlay", "raster-opacity", 0.92);
      }
      map.flyTo({
        center: [activeItem.center_lon, activeItem.center_lat],
        zoom: 10.3,
        pitch: 28,
        bearing: 0,
        duration: 900,
        essential: true,
      });
      return;
    }

    // Zoom out to ~350 km regional view & brighten roads + town labels so nearby towns are clearly visible
    setViewMode("region");
    if (styleReadyRef.current && map.getLayer("roads-overlay")) {
      map.setPaintProperty("roads-overlay", "raster-opacity", 0.78);
      map.setPaintProperty("labels-overlay", "raster-opacity", 1.0);
    }
    const latSpan = 2.6;
    const lonSpan = 3.2;
    map.fitBounds(
      [
        [activeItem.center_lon - lonSpan, activeItem.center_lat - latSpan],
        [activeItem.center_lon + lonSpan, activeItem.center_lat + latSpan],
      ],
      {
        padding: { top: 54, bottom: 50, left: 20, right: 44 },
        pitch: 0,
        bearing: 0,
        duration: 850,
        essential: true,
      }
    );
  };

  return (
    <div className="relative h-full w-full overflow-hidden rounded-2xl border border-white/10 bg-[#0b0e14]">
      <div ref={containerRef} className="h-full w-full" />

      {/* Minimal Top Overlay Bar — aligned to card inner grid (left-3.5 / 14px) */}
      <div className="pointer-events-none absolute left-3.5 right-3.5 top-3 flex items-start justify-between gap-1.5 sm:gap-2">
        <div className="pointer-events-auto flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={handleResetOverview}
            className={`min-h-[34px] whitespace-nowrap rounded-full border px-2.5 py-1.5 text-[11px] font-medium backdrop-blur-md transition active:scale-[0.97] sm:min-h-0 sm:px-3 sm:py-1.5 sm:text-xs cursor-pointer ${
              viewMode === "australia"
                ? "border-white bg-white text-zinc-950"
                : "border-white/15 bg-zinc-950/80 text-zinc-100 hover:bg-zinc-900"
            }`}
          >
            All Australia
          </button>
          {activeItem && (
            <button
              type="button"
              onClick={handleContextZoom}
              className={`min-h-[34px] whitespace-nowrap rounded-full border px-2.5 py-1.5 text-[11px] font-medium backdrop-blur-md transition active:scale-[0.97] sm:min-h-0 sm:px-3 sm:py-1.5 sm:text-xs cursor-pointer ${
                viewMode === "region"
                  ? "border-orange-400/70 bg-orange-500/20 text-orange-200 hover:bg-orange-500/30"
                  : viewMode === "australia"
                  ? "border-orange-400/50 bg-zinc-950/85 text-orange-200 hover:bg-zinc-900"
                  : "border-white/15 bg-zinc-950/80 text-zinc-200 hover:bg-zinc-900"
              }`}
            >
              {viewMode === "fire" ? "Nearby Towns" : "Zoom to Fire"}
            </button>
          )}
        </div>

        {/* Clean Smooth Contour vs 1km Grid Switch */}
        <div className="pointer-events-auto flex shrink-0 items-center rounded-full border border-white/15 bg-zinc-950/80 p-0.5 text-[11px] backdrop-blur-md sm:text-xs">
          <button
            type="button"
            onClick={() => onToggleVisualStyle("smooth")}
            className={`min-h-[30px] whitespace-nowrap rounded-full px-2.5 py-1 font-medium transition active:scale-[0.97] sm:min-h-0 cursor-pointer ${
              visualStyle === "smooth" ? "bg-white text-zinc-950" : "text-zinc-300 hover:text-white"
            }`}
          >
            Smooth
          </button>
          <button
            type="button"
            onClick={() => onToggleVisualStyle("grid")}
            className={`min-h-[30px] whitespace-nowrap rounded-full px-2.5 py-1 font-medium transition active:scale-[0.97] sm:min-h-0 cursor-pointer ${
              visualStyle === "grid" ? "bg-white text-zinc-950" : "text-zinc-300 hover:text-white"
            }`}
          >
            1km Grid
          </button>
        </div>
      </div>

      {/* Bottom Bar: Left Info Button (aligned to x=27 grid) | Centered Legend (or Source Info) | Right Zoom Controls */}
      {!inspectedCell && (
        <div className="pointer-events-none absolute bottom-3 left-3.5 right-14 z-10 flex items-center gap-2">
          {/* Custom Info / Source Toggle Button */}
          <button
            type="button"
            onClick={() => setShowAttribution((v) => !v)}
            aria-label={showAttribution ? "Hide map sources" : "Show map sources"}
            title={showAttribution ? "Back to legend" : "Map & data sources"}
            className={`pointer-events-auto flex h-8 w-8 shrink-0 items-center justify-center rounded-full border backdrop-blur-md transition active:scale-[0.95] sm:h-7 sm:w-7 cursor-pointer ${
              showAttribution
                ? "border-white/70 bg-white text-zinc-950"
                : "border-white/20 bg-zinc-950/85 text-zinc-200 hover:border-white/40 hover:text-white"
            }`}
          >
            <Info className="h-3.5 w-3.5" />
          </button>

          {/* Centered Legend OR Data Source Attribution (never overlaps!) */}
          <div className="flex min-w-0 flex-1 justify-center">
            {showAttribution ? (
              <div className="pointer-events-auto flex max-w-full items-center gap-2 rounded-full border border-white/15 bg-zinc-950/90 px-3 py-1.5 text-[11px] text-zinc-200 shadow-lg backdrop-blur-md">
                <span className="truncate">
                  Satellite © Esri · Fire © NASA FIRMS · Weather © Open-Meteo
                </span>
              </div>
            ) : (
              <div className="pointer-events-auto flex flex-wrap items-center justify-center gap-x-2.5 gap-y-0.5 rounded-full border border-white/15 bg-zinc-950/85 px-3 py-1.5 text-[11px] text-zinc-200 shadow-lg backdrop-blur-md sm:gap-x-3 sm:px-3.5">
                <span className="flex items-center gap-1 whitespace-nowrap">
                  <span className="h-2 w-2 rounded-full border border-yellow-300 bg-red-500/85 sm:h-2.5 sm:w-2.5" />
                  Burning now
                </span>
                <span className="flex items-center gap-1 whitespace-nowrap">
                  <span className="h-2 w-2 rounded-full border border-dashed border-amber-400 bg-orange-600/45 sm:h-2.5 sm:w-2.5" />
                  Next 12h risk
                </span>
                <span className="flex items-center gap-1 whitespace-nowrap">
                  <span className="h-0.5 w-2.5 bg-sky-400 sm:w-3" />
                  Wind
                </span>
                {mapMode === "audit" && (
                  <span className="flex items-center gap-1 whitespace-nowrap">
                    <span className="h-2 w-2 rounded-full border border-emerald-400 bg-emerald-500/50 sm:h-2.5 sm:w-2.5" />
                    Actual 12h
                  </span>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Clean Tap-to-Inspect Card */}
      {inspectedCell && activeItem && (
        <div className="pointer-events-auto absolute bottom-3 left-3.5 right-14 z-20 max-w-sm rounded-2xl border border-white/15 bg-zinc-950/95 p-3.5 text-xs shadow-2xl backdrop-blur-xl">
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-1.5">
                {inspectedCell.burningNow ? (
                  <span className="rounded-full bg-red-500/20 px-2 py-0.5 text-[11px] font-semibold text-red-300">
                    Active fire now
                  </span>
                ) : (
                  <span className="rounded-full bg-orange-500/20 px-2 py-0.5 text-[11px] font-semibold text-orange-300 tabular-nums">
                    {inspectedCell.probPct.toFixed(0)}% chance of burning in 12h
                  </span>
                )}
                {mapMode === "audit" && inspectedCell.burnedAtT1 && (
                  <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 text-[11px] font-semibold text-emerald-300">
                    Burned 12h later
                  </span>
                )}
              </div>
              <div className="mt-1 truncate font-semibold text-white">
                {activeItem.location_name || activeItem.region}
              </div>
            </div>
            <button
              type="button"
              onClick={() => setInspectedCell(null)}
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-zinc-400 transition hover:bg-white/10 hover:text-white active:scale-[0.95] cursor-pointer"
              aria-label="Close cell details"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="mt-2.5 flex items-center justify-between gap-2 border-t border-white/10 pt-2.5">
            <span className="font-mono text-[11px] text-zinc-400 tabular-nums">
              {inspectedCell.lat.toFixed(4)}, {inspectedCell.lon.toFixed(4)}
            </span>
            <a
              href={googleMapsSatelliteUrl(inspectedCell.lat, inspectedCell.lon)}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex min-h-[34px] items-center gap-1 rounded-full bg-white/10 px-3 py-1 text-[11px] font-medium text-white transition hover:bg-white/20 active:scale-[0.97]"
            >
              Google Maps
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        </div>
      )}
    </div>
  );
}
