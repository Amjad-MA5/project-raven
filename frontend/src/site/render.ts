/** Grid layers as RGBA images, one pixel per cell, row 0 = north (wrap in ImageData to draw). */
import type { GridSpec } from './bundle.ts';

export interface Rgba { width: number; height: number; data: Uint8ClampedArray }

const SUN = (() => {
  const az = (315 * Math.PI) / 180;
  const alt = (45 * Math.PI) / 180;
  return { x: Math.sin(az) * Math.cos(alt), y: Math.cos(az) * Math.cos(alt), z: Math.sin(alt) };
})();
const EXAGGERATION = 2;

/** Light from the north-west; a missing neighbour counts as the cell's own height, a missing cell is transparent. */
export function hillshade(dem: Float32Array, grid: GridSpec): Rgba {
  const { width: w, height: h, cellM } = grid;
  const data = new Uint8ClampedArray(w * h * 4);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const i = r * w + c;
      const z = dem[i];
      if (Number.isNaN(z)) continue;
      const at = (rr: number, cc: number) => {
        if (rr < 0 || cc < 0 || rr >= h || cc >= w) return z;
        const v = dem[rr * w + cc];
        return Number.isNaN(v) ? z : v;
      };
      const gx = ((at(r, c + 1) - at(r, c - 1)) / (2 * cellM)) * EXAGGERATION;
      const gy = ((at(r - 1, c) - at(r + 1, c)) / (2 * cellM)) * EXAGGERATION; // row − 1 is north
      const shade = Math.max(0, (-gx * SUN.x - gy * SUN.y + SUN.z) / Math.hypot(gx, gy, 1));
      const v = 28 + 200 * shade;
      data.set([v * 0.9, v * 0.95, v, 255], i * 4);
    }
  }
  return { width: w, height: h, data };
}

const CUT = [46, 134, 193];
const FILL = [214, 69, 65];
const PALE = [236, 240, 245];

/** Cut blue, fill red, stronger with depth up to `range` m; transparent inside the deadband, outside, or no data. */
export function heatmap(dz: Float32Array, cells: Uint8Array, deadband: number, range = 2): Rgba {
  const data = new Uint8ClampedArray(dz.length * 4);
  for (let i = 0; i < dz.length; i++) {
    const d = dz[i];
    if (!cells[i] || Number.isNaN(d) || Math.abs(d) <= deadband) continue;
    const t = Math.min(Math.abs(d) / range, 1);
    const base = d < 0 ? CUT : FILL;
    const k = 0.35 + 0.65 * t;
    data.set([PALE[0] + (base[0] - PALE[0]) * k, PALE[1] + (base[1] - PALE[1]) * k, PALE[2] + (base[2] - PALE[2]) * k, 90 + 165 * t], i * 4);
  }
  return { width: 0, height: 0, data };
}

/** compare.py's legend: at OKD, pavement layers, at EP, above design, below EP; 5 (no data) transparent. */
export const STATE_COLOURS = ['#2b2b2b', '#7f7f7f', '#e0a526', '#c0392b', '#2e86c1'];
const STATE_RGB = STATE_COLOURS.map((h) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16)));

export function stateImage(states: Uint8Array): Rgba {
  const data = new Uint8ClampedArray(states.length * 4);
  for (let i = 0; i < states.length; i++) {
    const rgb = STATE_RGB[states[i]];
    if (rgb) data.set([...rgb, 215], i * 4);
  }
  return { width: 0, height: 0, data };
}

/** Machine / stockpile mask in amber. */
export function maskImage(mask: Uint8Array, rgba: [number, number, number, number] = [255, 176, 32, 230]): Rgba {
  const data = new Uint8ClampedArray(mask.length * 4);
  for (let i = 0; i < mask.length; i++) if (mask[i]) data.set(rgba, i * 4);
  return { width: 0, height: 0, data };
}
