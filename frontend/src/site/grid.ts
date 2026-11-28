/**
 * Site maths on the bundle's shared grid (row 0 = north, index = row * width + col). Rules mirror
 * abhay_core/analysis/export_site_bundle.py so the map and the bill give the same numbers.
 */
import { ALIGNMENT_NOISE_LIMIT_M, ALIGNMENT_OFFSET_LIMIT_M, COVERAGE_LIMIT_PCT } from '../lib/risks.ts';
import type { AxisPoint, Bounds, Flight, GridSpec, PairQuality, Ring, SiteBundle } from './bundle.ts';

export const TOL = 0.05;
export const LOD = 0.1;
export const MAX_OFFSET_M = 40;

/** b − a − bias; NaN where either surface is missing. */
export function change(a: Float32Array, b: Float32Array, bias: number): Float32Array {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = b[i] - a[i] - bias;
  return out;
}

/** Cut and fill as positive volumes beyond the deadband, in counted cells outside the mask. */
export function cutFill(dz: Float32Array, cells: Uint8Array, deadband: number, mask?: Uint8Array, cellM = 1) {
  let cut = 0;
  let fill = 0;
  let n = 0;
  for (let i = 0; i < dz.length; i++) {
    const d = dz[i];
    if (!cells[i] || Number.isNaN(d) || (mask && mask[i])) continue;
    n++;
    if (d < -deadband) cut -= d;
    else if (d > deadband) fill += d;
  }
  const a = cellM * cellM;
  return { cutM3: cut * a, fillM3: fill * a, netM3: (fill - cut) * a, areaM2: n * a };
}

// ponytail: full sort, O(n log n) — ~1 s for the ~7 M stable cells of K158; quickselect if it shows up
function median(v: Float32Array): number {
  v.sort();
  const h = v.length >> 1;
  return v.length % 2 ? v[h] : (v[h - 1] + v[h]) / 2;
}

/** Alignment of flight b against a: bias and NMAD of dz on stable ground (outside the footprint, |dz| < 0.5 m). */
export function pairQuality(a: Float32Array, b: Float32Array, foot: Uint8Array): { biasM: number; nmadM: number; coveragePct: number } {
  const dz = change(a, b, 0);
  const all = new Float32Array(dz.length);
  let n = 0;
  let inFoot = 0;
  let covered = 0;
  for (let i = 0; i < dz.length; i++) {
    const d = dz[i];
    if (foot[i]) {
      inFoot++;
      if (!Number.isNaN(d)) covered++;
    } else if (Math.abs(d) < 0.5) all[n++] = d;
  }
  const s = all.subarray(0, n);
  const biasM = median(s);
  const nmadM = 1.4826 * median(s.map((d) => Math.abs(d - biasM)));
  return { biasM, nmadM, coveragePct: (100 * covered) / inFoot };
}

/** Region cells that scipy's binary_erosion (cross structure, border 0) removes: a 4-neighbour outside region or grid. */
export function boundaryCount(region: Uint8Array, width: number, at: Iterable<number> = region.keys()): number {
  const n = region.length;
  let k = 0;
  for (const i of at) {
    if (!region[i]) continue;
    const c = i % width;
    if (c === 0 || c === width - 1 || i < width || i >= n - width || !region[i - 1] || !region[i + 1] || !region[i - width] || !region[i + width]) k++;
  }
  return k;
}

export function footprint(okd: Float32Array, ep: Float32Array): Uint8Array {
  const out = new Uint8Array(okd.length);
  for (let i = 0; i < okd.length; i++) out[i] = Number.isNaN(okd[i]) && Number.isNaN(ep[i]) ? 0 : 1;
  return out;
}

/** Cells whose centres fall inside the ring (even-odd rule). */
export function polygonCells(grid: GridSpec, ring: Ring): Uint8Array {
  const { cellM: c, x0, y0, width, height } = grid;
  const out = new Uint8Array(width * height);
  if (ring.length < 3) return out;
  const xs = ring.map((p) => p[0]);
  const ys = ring.map((p) => p[1]);
  const c0 = Math.max(0, Math.floor((Math.min(...xs) - x0) / c));
  const c1 = Math.min(width - 1, Math.ceil((Math.max(...xs) - x0) / c));
  const r0 = Math.max(0, Math.floor((y0 - Math.max(...ys)) / c));
  const r1 = Math.min(height - 1, Math.ceil((y0 - Math.min(...ys)) / c));
  for (let r = r0; r <= r1; r++) {
    const y = y0 - (r + 0.5) * c;
    for (let col = c0; col <= c1; col++) {
      const x = x0 + (col + 0.5) * c;
      let inside = false;
      for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const [xi, yi] = ring[i];
        const [xj, yj] = ring[j];
        if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
      }
      if (inside) out[r * width + col] = 1;
    }
  }
  return out;
}

/** compare.py's states: 0 at OKD, 1 pavement, 2 at EP, 3 above design, 4 below EP, 5 no data / outside. */
export function classify(dem: Float32Array, okd: Float32Array, ep: Float32Array, tol = TOL): Uint8Array {
  const out = new Uint8Array(dem.length);
  for (let i = 0; i < dem.length; i++) {
    const z = dem[i];
    const o = okd[i];
    const e = ep[i];
    const hasOkd = !Number.isNaN(o);
    if (Number.isNaN(z) || (!hasOkd && Number.isNaN(e))) out[i] = 5;
    else if (hasOkd && Math.abs(z - o) <= tol) out[i] = 0;
    else if (hasOkd && z > e + tol && z < o - tol) out[i] = 1;
    else if (Math.abs(z - e) <= tol) out[i] = 2;
    else if (z > (hasOkd ? o : e) + tol) out[i] = 3;
    else if (z < e - tol) out[i] = 4;
    else out[i] = 5;
  }
  return out;
}

// --- stations ----------------------------------------------------------------------------------------------

const BUCKET_M = 16;
interface AxisIndex { minX: number; minY: number; nx: number; ny: number; buckets: Map<number, number[]> }
const axisIndexes = new WeakMap<AxisPoint[], AxisIndex>();

function axisIndex(axis: AxisPoint[]): AxisIndex {
  let idx = axisIndexes.get(axis);
  if (idx) return idx;
  const minX = Math.min(...axis.map((p) => p[0]));
  const minY = Math.min(...axis.map((p) => p[1]));
  const nx = Math.floor((Math.max(...axis.map((p) => p[0])) - minX) / BUCKET_M) + 1;
  const ny = Math.floor((Math.max(...axis.map((p) => p[1])) - minY) / BUCKET_M) + 1;
  const buckets = new Map<number, number[]>();
  axis.forEach(([x, y], k) => {
    const key = Math.floor((x - minX) / BUCKET_M) * ny + Math.floor((y - minY) / BUCKET_M);
    (buckets.get(key) ?? buckets.set(key, []).get(key)!).push(k);
  });
  idx = { minX, minY, nx, ny, buckets };
  axisIndexes.set(axis, idx);
  return idx;
}

function nearestVertex(axis: AxisPoint[], x: number, y: number): number {
  const { minX, minY, nx, ny, buckets } = axisIndex(axis);
  const bx = Math.floor((x - minX) / BUCKET_M);
  const by = Math.floor((y - minY) / BUCKET_M);
  let best = -1;
  let bd = Infinity;
  const maxR = Math.max(Math.abs(bx), Math.abs(by), Math.abs(nx - bx), Math.abs(ny - by)) + 1;
  for (let r = 0; r <= maxR; r++) {
    for (let dx = -r; dx <= r; dx++) {
      for (let dy = -r; dy <= r; dy++) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) !== r) continue;
        const cx = bx + dx;
        const cy = by + dy;
        if (cx < 0 || cy < 0 || cx >= nx || cy >= ny) continue;
        for (const k of buckets.get(cx * ny + cy) ?? []) {
          const d = (axis[k][0] - x) ** 2 + (axis[k][1] - y) ** 2;
          if (d < bd) [bd, best] = [d, k];
        }
      }
    }
    if (best >= 0 && bd <= (r * BUCKET_M) ** 2) break;
  }
  return best;
}

/** Projection onto the axis polyline; offset > 0 = left of travel; onAxis false beyond either end. */
export function stationOf(axis: AxisPoint[], x: number, y: number): { station: number; offset: number; onAxis: boolean } {
  const k = nearestVertex(axis, x, y);
  let best = Infinity;
  const res = { station: 0, offset: 0, onAxis: false };
  for (const kk of [k - 1, k]) {
    if (kk < 0 || kk >= axis.length - 1) continue;
    const [x0, y0, s0] = axis[kk];
    const vx = axis[kk + 1][0] - x0;
    const vy = axis[kk + 1][1] - y0;
    const L = Math.hypot(vx, vy);
    const ux = vx / L;
    const uy = vy / L;
    const rx = x - x0;
    const ry = y - y0;
    const t = rx * ux + ry * uy;
    const tc = Math.min(Math.max(t, 0), L);
    const o = ux * ry - uy * rx;
    const dist = Math.hypot(t - tc, o);
    if (dist < best) {
      best = dist;
      res.station = s0 + tc;
      res.offset = o;
      res.onAxis = !((kk === 0 && t < 0) || (kk === axis.length - 2 && t > L));
    }
  }
  return res;
}

interface Stations { cells: Int32Array; station: Float32Array; main: Uint8Array }
const stationCache = new WeakMap<Uint8Array, Stations>();

/** Station and main-axis flag for every footprint cell (cached per footprint array). */
function stations(grid: GridSpec, axis: AxisPoint[], foot: Uint8Array): Stations {
  let s = stationCache.get(foot);
  if (s) return s;
  const idx: number[] = [];
  for (let i = 0; i < foot.length; i++) if (foot[i]) idx.push(i);
  const cells = Int32Array.from(idx);
  const station = new Float32Array(cells.length);
  const main = new Uint8Array(cells.length);
  cells.forEach((i, n) => {
    const p = stationOf(axis, grid.x0 + ((i % grid.width) + 0.5) * grid.cellM, grid.y0 - (Math.floor(i / grid.width) + 0.5) * grid.cellM);
    station[n] = p.station;
    main[n] = p.onAxis && Math.abs(p.offset) <= MAX_OFFSET_M ? 1 : 0;
  });
  s = { cells, station, main };
  stationCache.set(foot, s);
  return s;
}

/**
 * Footprint cells of a bill section, as the exporter groups them: main-axis cells with from ≤ station < to (the
 * last section also takes the axis end). A range starting at the axis end is the exporter's off-axis row.
 */
export function sectionCells(grid: GridSpec, axis: AxisPoint[], foot: Uint8Array, from: number, to: number): Uint8Array {
  const out = new Uint8Array(foot.length);
  const length = axis[axis.length - 1][2];
  const { cells, station, main } = stations(grid, axis, foot);
  const offAxis = from >= length - 0.05;
  const toEnd = to >= length - 0.05;
  for (let n = 0; n < cells.length; n++) {
    const take = offAxis ? !main[n] : main[n] && station[n] >= from && (station[n] < to || toEnd);
    if (take) out[cells[n]] = 1;
  }
  return out;
}

// --- bill quantities ---------------------------------------------------------------------------------------

const derived = new WeakMap<SiteBundle, { foot: Uint8Array; dz: Map<string, Float32Array>; states: Map<string, Uint8Array> }>();
function cache(b: SiteBundle) {
  let d = derived.get(b);
  if (!d) derived.set(b, (d = { foot: footprint(b.design.okd, b.design.ep), dz: new Map(), states: new Map() }));
  return d;
}

export function union(a?: Uint8Array, b?: Uint8Array): Uint8Array | undefined {
  if (!a || !b) return a ?? b;
  return a.map((v, i) => v | b[i]);
}

/** World bounds of the marked cells, or null if none are marked. */
export function cellsBounds(grid: GridSpec, cells: Uint8Array): Bounds | null {
  let r0 = Infinity, r1 = -1, c0 = Infinity, c1 = -1;
  for (let i = 0; i < cells.length; i++) {
    if (!cells[i]) continue;
    const r = Math.floor(i / grid.width), c = i % grid.width;
    if (r < r0) r0 = r;
    if (r > r1) r1 = r;
    if (c < c0) c0 = c;
    if (c > c1) c1 = c;
  }
  if (r1 < 0) return null;
  const m = grid.cellM;
  return [grid.x0 + c0 * m, grid.y0 - (r1 + 1) * m, grid.x0 + (c1 + 1) * m, grid.y0 - r0 * m];
}

/** The bundle's footprint, the same array sectionQuantities uses (so the station cache is shared). */
export const bundleFootprint = (b: SiteBundle): Uint8Array => cache(b).foot;

/** Layer-status areas by item, from a cell's state, surface height and OKD (NaN compares false). */
const AREAS: Record<string, (s: number, z: number, o: number) => boolean> = {
  '01.0040': (s) => s <= 2,
  '02.0020': (_, z, o) => z <= o + TOL && z >= o - 0.1 - TOL, // base course laid
  '02.0030': (_, z, o) => z <= o + TOL && z >= o - 0.04 - TOL, // binder laid
  '02.0040': (s) => s === 0,
};

/**
 * {oz: previous / cumulative / uncertainty} for one station range, from the first flight to the last two (exporter
 * rules). Uncertainty is at the current flight: |bias| × counted volume cells, or the area region's boundary cells.
 */
export function sectionQuantities(b: SiteBundle, from: number, to: number): Record<string, { previous: number; cumulative: number; uncertainty: number }> {
  const c = cache(b);
  const { okd, ep } = b.design;
  const cellA = b.grid.cellM ** 2;
  const cells = sectionCells(b.grid, b.design.axis, c.foot, from, to);
  const idx: number[] = [];
  for (let i = 0; i < cells.length; i++) if (cells[i]) idx.push(i);
  const reg = new Uint8Array(cells.length); // one item's region at a time, cleared after
  const first = b.flights[0];
  const at = (f: Flight) => {
    const bias = b.quality.find((q) => q.from === first.id && q.to === f.id)?.biasM ?? 0;
    let dz = c.dz.get(f.id);
    if (!dz) c.dz.set(f.id, (dz = change(first.dem, f.dem, bias)));
    let st = c.states.get(f.id);
    if (!st) c.states.set(f.id, (st = classify(f.dem, okd, ep)));
    const v = cutFill(dz, cells, LOD, union(first.mask, f.mask), b.grid.cellM);
    const unc = Math.abs(bias) * v.areaM2;
    const out: Record<string, [number, number]> = { '01.0020': [v.cutM3, unc], '01.0030': [v.fillM3, unc] };
    for (const [oz, inArea] of Object.entries(AREAS)) {
      let n = 0;
      for (const i of idx) {
        if (inArea(st[i], f.dem[i], okd[i])) {
          reg[i] = 1;
          n++;
        }
      }
      out[oz] = [n * cellA, boundaryCount(reg, b.grid.width, idx) * cellA];
      for (const i of idx) reg[i] = 0;
    }
    return out;
  };
  const prev = at(b.flights[b.flights.length - 2]);
  const cur = at(b.flights[b.flights.length - 1]);
  return Object.fromEntries(Object.keys(cur).map((oz) => [oz, { previous: prev[oz][0], cumulative: cur[oz][0], uncertainty: cur[oz][1] }]));
}

// --- cross sections ----------------------------------------------------------------------------------------

/** Bilinear height at (x, y); NaN outside the grid or next to a missing cell. */
export function sample(grid: GridSpec, z: Float32Array, x: number, y: number): number {
  const u = (x - grid.x0) / grid.cellM - 0.5;
  const v = (grid.y0 - y) / grid.cellM - 0.5;
  const c = Math.floor(u);
  const r = Math.floor(v);
  if (c < 0 || r < 0 || c >= grid.width - 1 || r >= grid.height - 1) return NaN;
  const fu = u - c;
  const fv = v - r;
  const i = r * grid.width + c;
  const top = z[i] * (1 - fu) + z[i + 1] * fu;
  const bottom = z[i + grid.width] * (1 - fu) + z[i + grid.width + 1] * fu;
  return top * (1 - fv) + bottom * fv;
}

/** Point and unit direction of travel at a station (clamped to the axis). */
export function axisAt(axis: AxisPoint[], station: number): { x: number; y: number; dx: number; dy: number } {
  let lo = 0;
  let hi = axis.length - 2;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (axis[mid][2] <= station) lo = mid;
    else hi = mid - 1;
  }
  const [x0, y0, s0] = axis[lo];
  const [x1, y1, s1] = axis[lo + 1];
  const t = Math.min(Math.max((station - s0) / (s1 - s0 || 1), 0), 1);
  const L = Math.hypot(x1 - x0, y1 - y0) || 1;
  return { x: x0 + (x1 - x0) * t, y: y0 + (y1 - y0) * t, dx: (x1 - x0) / L, dy: (y1 - y0) / L };
}

/** Cross-section across the axis at a station; offsets > 0 are left of travel. */
export function profile(b: SiteBundle, station: number, flightIds: string[], half = 30, step = 0.5) {
  const p = axisAt(b.design.axis, station);
  const offsets: number[] = [];
  for (let o = -half; o <= half + 1e-9; o += step) offsets.push(Math.round(o * 1000) / 1000);
  const along = (z: Float32Array) => offsets.map((o) => sample(b.grid, z, p.x - p.dy * o, p.y + p.dx * o));
  const flights: Record<string, number[]> = {};
  for (const f of b.flights) if (flightIds.includes(f.id)) flights[f.id] = along(f.dem);
  return { offsets, okd: along(b.design.okd), ep: along(b.design.ep), flights };
}

// --- verdict -----------------------------------------------------------------------------------------------

export type VerdictReason = 'offset' | 'spread' | 'coverage';
/** The flight pair's alignment against the limits Raven's risk check uses. */
export function verdict(q?: PairQuality): { level: 'ok' | 'warn' | 'none'; reasons: VerdictReason[] } {
  if (!q) return { level: 'none', reasons: [] };
  const reasons: VerdictReason[] = [];
  if (Math.abs(q.biasM) > ALIGNMENT_OFFSET_LIMIT_M) reasons.push('offset');
  if (q.nmadM > ALIGNMENT_NOISE_LIMIT_M) reasons.push('spread');
  if (q.coveragePct < COVERAGE_LIMIT_PCT) reasons.push('coverage');
  return { level: reasons.length ? 'warn' : 'ok', reasons };
}
