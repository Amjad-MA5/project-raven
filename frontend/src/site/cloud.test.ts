import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { GridSpec } from './bundle.ts';
import { gridCloud } from './cloud.ts';

type P = [number, number, number];
const SCALE = 0.001;
const OFFSET: P = [-5, -5, 100];

/** LAS file without VLRs; minor 4 uses the 64-bit point count (legacy count 0, as format 6 requires). */
function las(minor: 2 | 4, fmt: number, recLen: number, pts: P[]): Blob {
  const head = minor === 4 ? 375 : 227;
  const buf = new ArrayBuffer(head + pts.length * recLen);
  const v = new DataView(buf);
  'LASF'.split('').forEach((ch, i) => v.setUint8(i, ch.charCodeAt(0)));
  v.setUint8(24, 1);
  v.setUint8(25, minor);
  v.setUint16(94, head, true);
  v.setUint32(96, head, true);
  v.setUint8(104, fmt);
  v.setUint16(105, recLen, true);
  if (minor === 4) v.setBigUint64(247, BigInt(pts.length), true);
  else v.setUint32(107, pts.length, true);
  for (let k = 0; k < 3; k++) {
    v.setFloat64(131 + 8 * k, SCALE, true);
    v.setFloat64(155 + 8 * k, OFFSET[k], true);
  }
  pts.forEach((p, n) => {
    for (let k = 0; k < 3; k++) v.setInt32(head + n * recLen + 4 * k, Math.round((p[k] - OFFSET[k]) / SCALE), true);
  });
  return new Blob([buf]);
}

const GRID: GridSpec = { cellM: 1, x0: 0, y0: 4, width: 4, height: 4 };
const PTS: P[] = [
  [0.2, 3.5, 1], [0.8, 3.1, 2], [0.5, 3.9, 3], [0.1, 3.2, 4], // row 0 col 0: mean 2.5
  [3.5, 1.5, 7], [3.2, 1.2, 8], [3.9, 1.9, 9], // row 2 col 3: 3 points, below MINPTS
  [-1, 2, 5], [2, 10, 5], // outside
];

describe.each([
  ['LAS 1.4 format 6', 4, 6, 30],
  ['LAS 1.2 format 3', 2, 3, 34],
] as const)('gridCloud %s', (_, minor, fmt, recLen) => {
  it('averages z per cell and drops sparse cells', async () => {
    const seen: number[] = [];
    const g = await gridCloud(las(minor, fmt, recLen, PTS), GRID, (f) => seen.push(f));
    expect(g.points).toBe(9);
    expect(g.inGrid).toBe(7);
    expect(g.dem[0]).toBeCloseTo(2.5, 5);
    expect([...g.dem].filter((z) => !Number.isNaN(z))).toHaveLength(1);
    expect(seen.at(-1)).toBe(1);
  });
});

it('does not count points as in the grid when their cell is not a number', async () => {
  const g = await gridCloud(las(4, 6, 30, PTS), { ...GRID, cellM: NaN });
  expect(g.points).toBe(9);
  expect(g.inGrid).toBe(0);
});

it('rejects with AbortError when aborted', async () => {
  const ac = new AbortController();
  ac.abort();
  await expect(gridCloud(las(4, 6, 30, PTS), GRID, undefined, ac.signal)).rejects.toMatchObject({ name: 'AbortError' });
});

const LAZ = 'D:/Cluade_WS/Hackathon_CTRL/sample-clouds/autzen_2026-11-05.laz';
describe.skipIf(!existsSync(LAZ))('gridCloud LAZ (local sample)', () => {
  it('decodes every point of a real LAZ 1.2 file', async () => {
    const grid: GridSpec = { cellM: 1, x0: 636001, y0: 849498, width: 1180, height: 564 };
    const g = await gridCloud(new Blob([readFileSync(LAZ)]), grid);
    expect(g.points).toBe(110000);
    expect(g.inGrid).toBe(110000);
    const finite = [...g.dem].filter((z) => !Number.isNaN(z));
    expect(finite.length).toBeGreaterThan(0);
    for (const z of finite) {
      expect(z).toBeGreaterThanOrEqual(406.26 - 1e-3);
      expect(z).toBeLessThanOrEqual(520.51 + 1e-3);
    }
  });
});
