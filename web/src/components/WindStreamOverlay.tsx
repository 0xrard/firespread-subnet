"use client";

import { useEffect } from "react";
import type maplibregl from "maplibre-gl";

interface WindStreamOverlayProps {
  map: maplibregl.Map | null;
  centerLat: number;
  centerLon: number;
  ux: number;
  uy: number;
  windSpeedKmh: number;
}

interface TrailPoint {
  xKm: number;
  yKm: number;
}

interface WindParticle {
  xKm: number;
  yKm: number;
  age: number;
  maxAge: number;
  speedMul: number;
  sampleAccum: number;
  trail: TrailPoint[];
}

const FIELD_RADIUS_KM = 25.0;
const KM_PER_DEG_LAT = 111.32;
// Fixed trail-sampling cadence (40 Hz) so ribbon length stays identical on 60Hz, 120Hz, and 144Hz displays
const TRAIL_SAMPLE_DT = 0.025;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function flowVelocity(
  xKm: number,
  yKm: number,
  nx: number,
  ny: number,
  px: number,
  py: number
): [number, number] {
  const along = xKm * nx + yKm * ny;
  const across = xKm * px + yKm * py;
  // Gentle spatially coherent wave (~7% perpendicular curl) for organic Windy-style airflow
  const wave = 0.072 * Math.sin(along * 0.28 + across * 0.21);
  return [nx + px * wave, ny + py * wave];
}

function createParticle(
  nx: number,
  ny: number,
  px: number,
  py: number,
  baseLife: number,
  vKmPerSec: number,
  maxTrail: number,
  prewarm: boolean
): WindParticle {
  // Uniform disk distribution with subtle upwind bias so ribbons flow cleanly across the entire fire domain
  const r = FIELD_RADIUS_KM * Math.sqrt(Math.random());
  const theta = Math.random() * Math.PI * 2;
  let xKm = r * Math.cos(theta) - nx * FIELD_RADIUS_KM * 0.12;
  let yKm = r * Math.sin(theta) - ny * FIELD_RADIUS_KM * 0.12;

  const maxAge = baseLife * (0.78 + Math.random() * 0.44);
  const speedMul = 0.86 + Math.random() * 0.28;
  const age = prewarm ? Math.random() * maxAge : 0;
  const trail: TrailPoint[] = [{ xKm, yKm }];

  if (prewarm) {
    const warmSteps = Math.min(maxTrail - 1, Math.max(12, Math.floor((0.35 + Math.random() * 0.55) * maxTrail)));
    for (let s = 0; s < warmSteps; s++) {
      const [vx, vy] = flowVelocity(xKm, yKm, nx, ny, px, py);
      const stepDist = vKmPerSec * speedMul * TRAIL_SAMPLE_DT;
      xKm += vx * stepDist;
      yKm += vy * stepDist;
      trail.push({ xKm, yKm });
    }
  }

  return { xKm, yKm, age, maxAge, speedMul, sampleAccum: 0, trail };
}

/**
 * Windy-style animated atmospheric wind streamlines projected onto MapLibre's live camera.
 *
 * Particles evolve in local geographic km around the active fire and project via `map.project()`,
 * keeping streamlines locked to real coordinates during pan, zoom, and 3D pitch without blocking
 * pointer events. Mounts directly after the WebGL map canvas so fire pins, labels, and map controls
 * stay sharp above the airflow.
 */
export default function WindStreamOverlay({
  map,
  centerLat,
  centerLon,
  ux,
  uy,
  windSpeedKmh,
}: WindStreamOverlayProps) {
  useEffect(() => {
    if (!map) return;

    const vecSpeed = Math.hypot(ux, uy);
    const effectiveSpeed = Math.max(vecSpeed, windSpeedKmh || 0);
    if (vecSpeed < 0.4 || effectiveSpeed < 1.0) return;

    const nx = ux / vecSpeed;
    const ny = uy / vecSpeed;
    const px = -ny;
    const py = nx;
    const cosLat = Math.max(0.1, Math.cos((centerLat * Math.PI) / 180));
    const invLat = 1 / KM_PER_DEG_LAT;
    const invLon = 1 / (KM_PER_DEG_LAT * cosLat);

    const mapContainer = map.getContainer();
    const canvasContainer = map.getCanvasContainer();
    const canvas = document.createElement("canvas");
    canvas.className = "pointer-events-none absolute left-0 top-0";
    canvas.setAttribute("aria-hidden", "true");
    canvas.style.pointerEvents = "none";

    // Insert right after MapLibre's WebGL canvas so HTML markers and UI controls render cleanly above
    const glCanvas = map.getCanvas();
    if (glCanvas && glCanvas.parentNode === canvasContainer) {
      canvasContainer.insertBefore(canvas, glCanvas.nextSibling);
    } else {
      canvasContainer.appendChild(canvas);
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) {
      canvas.remove();
      return;
    }

    const isMobile = typeof window !== "undefined" && window.innerWidth < 640;
    const reducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

    const particleCount = isMobile ? 56 : 92;
    // Speed scales directly with real Open-Meteo wind_speed_kmh (calm breeze vs urgent bushfire gale)
    const vKmPerSec = clamp(2.1 + effectiveSpeed * 0.165, 2.3, 7.6);
    const baseLife = clamp(3.1 - effectiveSpeed * 0.028, 1.85, 3.1);
    // Framerate-independent silky ribbon history (~0.85s - 1.15s of flow -> ~38-68px streamlines at fire zoom)
    const maxTrail = clamp(Math.round(32 + effectiveSpeed * 0.42), 34, 46);
    const baseStrokeWidth = effectiveSpeed >= 22 ? 1.8 : 1.5;
    const speedOpacity = clamp(0.56 + effectiveSpeed * 0.011, 0.58, 0.88);

    const particles: WindParticle[] = Array.from({ length: particleCount }, () =>
      createParticle(nx, ny, px, py, baseLife, vKmPerSec, maxTrail, true)
    );

    let cssW = 0;
    let cssH = 0;
    let dpr = 1;

    const syncSize = () => {
      const rect = mapContainer.getBoundingClientRect();
      const glRect = glCanvas?.getBoundingClientRect();
      const nextDpr = Math.min(window.devicePixelRatio || 1, 2);
      const nextW = Math.max(1, Math.round(rect.width || glRect?.width || 0));
      const nextH = Math.max(1, Math.round(rect.height || glRect?.height || 0));
      if (nextW !== cssW || nextH !== cssH || nextDpr !== dpr) {
        cssW = nextW;
        cssH = nextH;
        dpr = nextDpr;
        canvas.style.width = `${cssW}px`;
        canvas.style.height = `${cssH}px`;
        canvas.width = Math.round(cssW * dpr);
        canvas.height = Math.round(cssH * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
    };

    syncSize();
    const resizeObserver =
      typeof ResizeObserver !== "undefined" ? new ResizeObserver(syncSize) : null;
    resizeObserver?.observe(mapContainer);

    const drawFrame = (dtSec: number) => {
      syncSize();
      ctx.clearRect(0, 0, cssW, cssH);

      const zoom = map.getZoom();
      // Fade streamlines cleanly out when zoomed out to continental All Australia view
      const zoomAlpha = clamp((zoom - 7.0) / 1.5, 0, 1);
      if (zoomAlpha <= 0.01) return;

      const margin = 64;

      for (let i = 0; i < particles.length; i++) {
        let p = particles[i];

        if (dtSec > 0) {
          p.age += dtSec;
          const [vx, vy] = flowVelocity(p.xKm, p.yKm, nx, ny, px, py);
          const stepDist = vKmPerSec * p.speedMul * dtSec;
          p.xKm += vx * stepDist;
          p.yKm += vy * stepDist;

          p.sampleAccum += dtSec;
          if (p.sampleAccum >= TRAIL_SAMPLE_DT) {
            p.sampleAccum -= TRAIL_SAMPLE_DT;
            p.trail.push({ xKm: p.xKm, yKm: p.yKm });
            if (p.trail.length > maxTrail) {
              p.trail.shift();
            }
          }

          if (p.age >= p.maxAge || Math.hypot(p.xKm, p.yKm) > FIELD_RADIUS_KM * 1.12) {
            p = createParticle(nx, ny, px, py, baseLife, vKmPerSec, maxTrail, false);
            particles[i] = p;
            continue;
          }
        }

        if (p.trail.length < 2) continue;

        const lifeProgress = clamp(p.age / p.maxAge, 0, 1);
        const lifeAlpha = reducedMotion ? 0.82 : Math.sin(Math.PI * lifeProgress);
        const rHead = Math.hypot(p.xKm, p.yKm);
        const radialAlpha = clamp((FIELD_RADIUS_KM * 1.05 - rHead) / (FIELD_RADIUS_KM * 0.34), 0, 1);
        const alpha = zoomAlpha * lifeAlpha * radialAlpha * speedOpacity;
        if (alpha < 0.025) continue;

        const projected: Array<{ x: number; y: number }> = [];
        let anyVisible = false;
        for (let t = 0; t < p.trail.length; t++) {
          const tp = p.trail[t];
          const pt = map.project([centerLon + tp.xKm * invLon, centerLat + tp.yKm * invLat]);
          if (
            pt.x >= -margin &&
            pt.x <= cssW + margin &&
            pt.y >= -margin &&
            pt.y <= cssH + margin
          ) {
            anyVisible = true;
          }
          projected.push({ x: pt.x, y: pt.y });
        }
        // Append live interpolated head position so 60/120Hz animation stays silky smooth
        const liveHead = map.project([centerLon + p.xKm * invLon, centerLat + p.yKm * invLat]);
        if (
          liveHead.x >= -margin &&
          liveHead.x <= cssW + margin &&
          liveHead.y >= -margin &&
          liveHead.y <= cssH + margin
        ) {
          anyVisible = true;
        }
        projected.push({ x: liveHead.x, y: liveHead.y });

        if (!anyVisible) continue;

        const tail = projected[0];
        const head = projected[projected.length - 1];
        const segLen = Math.hypot(head.x - tail.x, head.y - tail.y);
        if (segLen < 2.5) continue;

        // Pass 1: delicate dark contrast halo (gradient-faded so tail dissolves cleanly without dark smudges)
        const shadowGrad = ctx.createLinearGradient(tail.x, tail.y, head.x, head.y);
        shadowGrad.addColorStop(0, "rgba(2, 12, 27, 0)");
        shadowGrad.addColorStop(0.5, `rgba(2, 12, 27, ${(alpha * 0.22).toFixed(3)})`);
        shadowGrad.addColorStop(1, `rgba(2, 12, 27, ${(alpha * 0.36).toFixed(3)})`);

        ctx.beginPath();
        ctx.moveTo(projected[0].x, projected[0].y);
        for (let t = 1; t < projected.length; t++) {
          ctx.lineTo(projected[t].x, projected[t].y);
        }
        ctx.strokeStyle = shadowGrad;
        ctx.lineWidth = baseStrokeWidth + 1.4;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.stroke();

        // Pass 2: silky luminous sky-blue -> icy-white atmospheric streamline ribbon
        const grad = ctx.createLinearGradient(tail.x, tail.y, head.x, head.y);
        grad.addColorStop(0, "rgba(56, 189, 248, 0)");
        grad.addColorStop(0.28, `rgba(56, 189, 248, ${(alpha * 0.34).toFixed(3)})`);
        grad.addColorStop(0.72, `rgba(125, 211, 252, ${(alpha * 0.78).toFixed(3)})`);
        grad.addColorStop(1, `rgba(240, 249, 255, ${(alpha * 0.98).toFixed(3)})`);

        ctx.beginPath();
        ctx.moveTo(projected[0].x, projected[0].y);
        for (let t = 1; t < projected.length; t++) {
          ctx.lineTo(projected[t].x, projected[t].y);
        }
        ctx.strokeStyle = grad;
        ctx.lineWidth = baseStrokeWidth;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.stroke();
      }
    };

    if (reducedMotion) {
      drawFrame(0);
      const onCameraMove = () => drawFrame(0);
      map.on("move", onCameraMove);
      map.on("zoom", onCameraMove);
      map.on("resize", onCameraMove);
      return () => {
        map.off("move", onCameraMove);
        map.off("zoom", onCameraMove);
        map.off("resize", onCameraMove);
        resizeObserver?.disconnect();
        canvas.remove();
      };
    }

    let rafId = 0;
    let lastTs = performance.now();

    const tick = (now: number) => {
      if (document.hidden) {
        lastTs = now;
        rafId = window.requestAnimationFrame(tick);
        return;
      }
      const dtSec = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
      lastTs = now;
      drawFrame(dtSec);
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);

    return () => {
      window.cancelAnimationFrame(rafId);
      resizeObserver?.disconnect();
      canvas.remove();
    };
  }, [map, centerLat, centerLon, ux, uy, windSpeedKmh]);

  return null;
}
