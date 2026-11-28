import { MAX_OFFSET_M, footprint, stationOf } from './grid.ts';
import type { SiteBundle } from './bundle.ts';

export interface StripBucket { from: number; to: number; counts: number[]; dominant: number }

/** Footprint cells per station bucket and state (main-axis cells only, as the bill counts them). */
export function stripStates(b: SiteBundle, states: Uint8Array, step = 20): StripBucket[] {
  const { grid, design } = b;
  const axis = design.axis;
  if (axis.length < 2) return [];
  const length = axis[axis.length - 1][2];
  const n = Math.max(1, Math.ceil(length / step));
  const out: StripBucket[] = Array.from({ length: n }, (_, k) => ({
    from: k * step,
    to: Math.min(length, (k + 1) * step),
    counts: [0, 0, 0, 0, 0, 0],
    dominant: 5,
  }));
  const foot = footprint(design.okd, design.ep);
  for (let i = 0; i < foot.length; i++) {
    if (!foot[i]) continue;
    const p = stationOf(axis, grid.x0 + ((i % grid.width) + 0.5) * grid.cellM, grid.y0 - (Math.floor(i / grid.width) + 0.5) * grid.cellM);
    if (!p.onAxis || Math.abs(p.offset) > MAX_OFFSET_M) continue;
    out[Math.min(n - 1, Math.floor(p.station / step))].counts[Math.min(states[i], 5)]++;
  }
  for (const k of out) {
    let best = 0;
    for (let s = 1; s < 5; s++) if (k.counts[s] > k.counts[best]) best = s;
    k.dominant = k.counts[best] > 0 ? best : 5;
  }
  return out;
}

/** 1234 -> "1+234" (km+mmm). */
export function stationLabel(m: number): string {
  const r = Math.round(m);
  return `${Math.floor(r / 1000)}+${String(r % 1000).padStart(3, '0')}`;
}
