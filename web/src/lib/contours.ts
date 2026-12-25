/**
 * Smooth organic wildfire contour generator (Google Maps Wildfire perimeter style).
 *
 * Transforms FireSpread's 21×21 (1 km) probability & active-fire grids into smooth,
 * organic GeoJSON Polygon contours via:
 *   1. Zero-padded bilinear upsampling (3× resolution) + light 3×3 Gaussian smoothing
 *   2. Linearly interpolated Marching Squares iso-contour extraction
 *   3. Chaikin corner-cutting curve smoothing for natural fire-front boundaries
 */

function upsampleAndSmooth(grid: number[][], scale = 3, blurPasses = 1): number[][] {
  const n = grid.length;
  if (n === 0) return [];
  // Zero-pad by 1 cell on all sides so contours always close cleanly inside bounds
  const p = n + 2;
  const padded: number[][] = Array.from({ length: p }, (_, y) =>
    Array.from({ length: p }, (_, x) =>
      y >= 1 && y <= n && x >= 1 && x <= n ? grid[y - 1][x - 1] : 0
    )
  );

  const outSize = (p - 1) * scale + 1;
  let field: number[][] = Array.from({ length: outSize }, () => new Array<number>(outSize).fill(0));

  for (let oy = 0; oy < outSize; oy++) {
    const sy = oy / scale;
    const y0 = Math.min(Math.floor(sy), p - 2);
    const ty = sy - y0;
    for (let ox = 0; ox < outSize; ox++) {
      const sx = ox / scale;
      const x0 = Math.min(Math.floor(sx), p - 2);
      const tx = sx - x0;
      const v00 = padded[y0][x0];
      const v10 = padded[y0][x0 + 1];
      const v01 = padded[y0 + 1][x0];
      const v11 = padded[y0 + 1][x0 + 1];
      field[oy][ox] =
        (1 - tx) * (1 - ty) * v00 +
        tx * (1 - ty) * v10 +
        (1 - tx) * ty * v01 +
        tx * ty * v11;
    }
  }

  for (let pass = 0; pass < blurPasses; pass++) {
    const next: number[][] = Array.from({ length: outSize }, () => new Array<number>(outSize).fill(0));
    for (let y = 1; y < outSize - 1; y++) {
      for (let x = 1; x < outSize - 1; x++) {
        next[y][x] =
          (field[y - 1][x - 1] +
            2 * field[y - 1][x] +
            field[y - 1][x + 1] +
            2 * field[y][x - 1] +
            4 * field[y][x] +
            2 * field[y][x + 1] +
            field[y + 1][x - 1] +
            2 * field[y + 1][x] +
            field[y + 1][x + 1]) /
          16;
      }
    }
    field = next;
  }

  return field;
}

type Pt = [number, number];

// Marching squares edge lookup: corners (bl=1, br=2, tr=4, tl=8)
// Edges: 0=bottom(bl-br), 1=right(br-tr), 2=top(tr-tl), 3=left(tl-bl)
const MS_TABLE: Record<number, [number, number][]> = {
  1: [[3, 0]],
  2: [[0, 1]],
  3: [[3, 1]],
  4: [[1, 2]],
  5: [
    [3, 2],
    [1, 0],
  ],
  6: [[0, 2]],
  7: [[3, 2]],
  8: [[2, 3]],
  9: [[2, 0]],
  10: [
    [0, 3],
    [2, 1],
  ],
  11: [[2, 1]],
  12: [[1, 3]],
  13: [[1, 0]],
  14: [[0, 3]],
};

function interpEdge(edge: number, x: number, y: number, bl: number, br: number, tr: number, tl: number, level: number): Pt {
  const frac = (a: number, b: number) => {
    const d = b - a;
    if (Math.abs(d) < 1e-9) return 0.5;
    return Math.max(0.02, Math.min(0.98, (level - a) / d));
  };
  switch (edge) {
    case 0:
      return [x + frac(bl, br), y];
    case 1:
      return [x + 1, y + frac(br, tr)];
    case 2:
      return [x + 1 - frac(tr, tl), y + 1];
    case 3:
    default:
      return [x, y + 1 - frac(tl, bl)];
  }
}

function chaikinSmoothClosed(ring: Pt[], iterations = 2): Pt[] {
  let pts = ring;
  if (pts.length < 4) return pts;
  for (let it = 0; it < iterations; it++) {
    const next: Pt[] = [];
    const m = pts.length;
    for (let i = 0; i < m; i++) {
      const p0 = pts[i];
      const p1 = pts[(i + 1) % m];
      next.push([0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]]);
      next.push([0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]]);
    }
    pts = next;
  }
  return pts;
}

function extractIsoRings(field: number[][], level: number): Pt[][] {
  const h = field.length;
  const w = field[0]?.length ?? 0;
  if (h < 2 || w < 2) return [];

  const segments: [Pt, Pt][] = [];
  for (let y = 0; y < h - 1; y++) {
    for (let x = 0; x < w - 1; x++) {
      const bl = field[y][x];
      const br = field[y][x + 1];
      const tr = field[y + 1][x + 1];
      const tl = field[y + 1][x];
      let code = 0;
      if (bl >= level) code |= 1;
      if (br >= level) code |= 2;
      if (tr >= level) code |= 4;
      if (tl >= level) code |= 8;
      if (code === 0 || code === 15) continue;

      const pairs = MS_TABLE[code];
      if (!pairs) continue;
      for (const [e1, e2] of pairs) {
        const p1 = interpEdge(e1, x, y, bl, br, tr, tl, level);
        const p2 = interpEdge(e2, x, y, bl, br, tr, tl, level);
        segments.push([p1, p2]);
      }
    }
  }

  if (segments.length === 0) return [];

  // Chain segments into closed rings via quantized vertex keys
  const keyOf = (pt: Pt) => `${Math.round(pt[0] * 100)},${Math.round(pt[1] * 100)}`;
  const adj = new Map<string, number[]>();
  segments.forEach(([a, b], idx) => {
    const ka = keyOf(a);
    const kb = keyOf(b);
    if (!adj.has(ka)) adj.set(ka, []);
    if (!adj.has(kb)) adj.set(kb, []);
    adj.get(ka)!.push(idx);
    adj.get(kb)!.push(idx);
  });

  const used = new Uint8Array(segments.length);
  const rings: Pt[][] = [];

  for (let i = 0; i < segments.length; i++) {
    if (used[i]) continue;
    used[i] = 1;
    const [startPt, secondPt] = segments[i];
    const startKey = keyOf(startPt);
    const ring: Pt[] = [startPt, secondPt];
    let curPt = secondPt;

    for (let guard = 0; guard < segments.length + 2; guard++) {
      const curKey = keyOf(curPt);
      if (curKey === startKey && ring.length >= 3) break;
      const neighbors = adj.get(curKey) || [];
      let foundNext = false;
      for (const segIdx of neighbors) {
        if (used[segIdx]) continue;
        used[segIdx] = 1;
        const [a, b] = segments[segIdx];
        const nextPt = keyOf(a) === curKey ? b : a;
        ring.push(nextPt);
        curPt = nextPt;
        foundNext = true;
        break;
      }
      if (!foundNext) break;
    }

    if (ring.length >= 4) {
      // Remove duplicate closing point before Chaikin smoothing
      if (keyOf(ring[0]) === keyOf(ring[ring.length - 1])) {
        ring.pop();
      }
      if (ring.length >= 3) {
        rings.push(chaikinSmoothClosed(ring, 2));
      }
    }
  }

  return rings;
}

/**
 * Build smooth, organic GeoJSON Polygon contours (Google Maps wildfire style)
 * from a 21×21 local fire grid.
 */
export function buildSmoothContourGeoJSON(
  centerLat: number,
  centerLon: number,
  grid: number[][],
  level: number,
  options?: {
    cellSizeKm?: number;
    scale?: number;
    blurPasses?: number;
    properties?: Record<string, string | number>;
  }
): GeoJSON.FeatureCollection<GeoJSON.Polygon> {
  const n = grid.length;
  if (n === 0) return { type: "FeatureCollection", features: [] };

  const cellSizeKm = options?.cellSizeKm ?? 1.0;
  const scale = options?.scale ?? 3;
  const blurPasses = options?.blurPasses ?? 2;
  const radius = Math.floor(n / 2);
  const cosLat = Math.max(0.1, Math.cos((centerLat * Math.PI) / 180));

  const field = upsampleAndSmooth(grid, scale, blurPasses);
  const rings = extractIsoRings(field, level);

  const features: GeoJSON.Feature<GeoJSON.Polygon>[] = rings.map((ring) => {
    const coords: [number, number][] = ring.map(([fx, fy]) => {
      // Undo padding (+1) and upsampling (scale) back to original grid index
      const gx = fx / scale - 1;
      const gy = fy / scale - 1;
      const dxKm = (gx - radius) * cellSizeKm;
      const dyKm = (gy - radius) * cellSizeKm;
      const lat = centerLat + dyKm / 111.32;
      const lon = centerLon + dxKm / (111.32 * cosLat);
      return [lon, lat];
    });
    if (coords.length > 0) {
      coords.push(coords[0]);
    }
    return {
      type: "Feature",
      properties: { level, ...(options?.properties || {}) },
      geometry: {
        type: "Polygon",
        coordinates: [coords],
      },
    };
  });

  return { type: "FeatureCollection", features };
}
