import { describe, expect, it } from 'vitest';
import type { SiteBundle } from './bundle.ts';
import { stationLabel, stripStates } from './strip.ts';

// 100 x 100 m, 1 m cells, axis runs north -> south along x = 0 (so columns >= 40 are beyond MAX_OFFSET_M).
const W = 100;
const H = 100;
const bundle = {
  grid: { cellM: 1, x0: 0, y0: 100, width: W, height: H },
  design: {
    okd: new Float32Array(W * H),
    ep: new Float32Array(W * H),
    axis: [[0, 100, 0], [0, 0, 100]],
  },
} as unknown as SiteBundle;

const states = new Uint8Array(W * H);
for (let r = 0; r < H; r++)
  for (let c = 0; c < W; c++) states[r * W + c] = c >= 40 ? 4 : r < 20 ? 0 : r < 40 ? 2 : r < 60 ? 3 : 5;

describe('stripStates', () => {
  it('buckets main-axis cells by station and state', () => {
    const s = stripStates(bundle, states, 20);
    expect(s).toHaveLength(5);
    expect(s[0]).toMatchObject({ from: 0, to: 20, dominant: 0 });
    expect(s[0].counts).toEqual([800, 0, 0, 0, 0, 0]); // cols >= 40 excluded
    expect(s.map((k) => k.dominant)).toEqual([0, 2, 3, 5, 5]);
    expect(s[4].counts[5]).toBe(800);
  });

  it('last bucket is shorter', () => {
    const s = stripStates(bundle, states, 30);
    expect(s.map((k) => [k.from, k.to])).toEqual([[0, 30], [30, 60], [60, 90], [90, 100]]);
    expect(s.reduce((a, k) => a + k.counts.reduce((x, y) => x + y, 0), 0)).toBe(40 * 100);
  });

  it('labels stations', () => expect(stationLabel(1200)).toBe('1+200'));
});
