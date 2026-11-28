import { describe, expect, it } from 'vitest';
import type { SiteBundle } from '../site/bundle.ts';
import type { FlightFile } from './lasHeader.ts';
import { STAGES, type Progress } from './pipeline.ts';
import { OffSiteError, processClouds } from './processClouds.ts';

const N = 20;
const ROAD = (r: number) => r >= 6 && r <= 13; // design footprint rows

/** LAS 1.4 format 6 with four points per cell: z = road(r) inside the footprint, else 9. */
function cloud(road: number, shift = 0): Blob {
  const pts: [number, number, number][] = [];
  for (let r = 0; r < N; r++)
    for (let c = 0; c < N; c++)
      for (const [dx, dy] of [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]])
        pts.push([c + dx + shift, N - r - dy, ROAD(r) ? road : 9]);
  const head = 375, rec = 30;
  const v = new DataView(new ArrayBuffer(head + pts.length * rec));
  'LASF'.split('').forEach((ch, i) => v.setUint8(i, ch.charCodeAt(0)));
  v.setUint8(24, 1);
  v.setUint8(25, 4);
  v.setUint16(94, head, true);
  v.setUint32(96, head, true);
  v.setUint8(104, 6);
  v.setUint16(105, rec, true);
  v.setBigUint64(247, BigInt(pts.length), true);
  for (let k = 0; k < 3; k++) v.setFloat64(131 + 8 * k, 0.001, true);
  pts.forEach((p, n) => p.forEach((x, k) => v.setInt32(head + n * rec + 4 * k, Math.round(x / 0.001), true)));
  return new Blob([v.buffer]);
}

const flight = (date: string, file: Blob): FlightFile => ({
  fileName: `K158_${date}.las`, sizeBytes: file.size, version: '1.4', pointFormat: 6, compressed: false,
  pointCount: 1600, bounds: [0, 0, 0, N, N, 20], software: 'test', crsName: '', date, file,
});

const grid = (f: (r: number) => number) => Float32Array.from({ length: N * N }, (_, i) => f(Math.floor(i / N)));
const base = (): SiteBundle => ({
  project: { name: 'Test', number: '1' },
  grid: { cellM: 1, x0: 0, y0: N, width: N, height: N },
  design: {
    okd: grid((r) => (ROAD(r) ? 10 : NaN)),
    ep: grid((r) => (ROAD(r) ? 9.5 : NaN)),
    outlineOkd: [], outlineEp: [],
    axis: [[0, 10, 0], [N, 10, N]],
  },
  flights: [
    { id: '2025-01-22', date: '2025-01-22', dem: grid(() => 9) },
    { id: '2026-11-05', date: '2026-11-05', dem: grid(() => 42) }, // stored result the import replaces
  ],
  quality: [],
  objects: [],
});

describe('processClouds', () => {
  it('grids both flights, keeps earlier ones as baseline and bills from them', async () => {
    const seen: Progress[] = [];
    const { bundle, set } = await processClouds(
      base(),
      { previous: flight('2026-01-15', cloud(9.5)), current: flight('2026-11-05', cloud(10)) },
      (p) => seen.push(p),
    );
    expect(bundle.flights.map((f) => f.id)).toEqual(['2025-01-22', '2026-01-15', '2026-11-05']);
    expect(bundle.flights[2].dem[7 * N + 3]).toBeCloseTo(10, 3);
    expect(bundle.quality).toHaveLength(3);
    expect(bundle.quality.every((q) => Math.abs(q.biasM) < 1e-3 && q.coveragePct === 100)).toBe(true);
    expect(set.source).toBe('browser-processing');
    expect(bundle.measurements).toBe(set);
    // 160 footprint cells raised by 1 m against the baseline; previous flight raised them by 0.5 m.
    const fill = set.measurements.filter((m) => m.oz === '01.0030');
    expect(fill.reduce((s, m) => s + m.qtyCumulative, 0)).toBeCloseTo(160, 0);
    expect(fill.reduce((s, m) => s + m.qtyPrevious, 0)).toBeCloseTo(80, 0);
    expect(seen.at(-1)?.stage).toBe(STAGES.length - 1);
  });

  it('refuses clouds that miss the design area', async () => {
    await expect(
      processClouds(base(), { previous: flight('2026-01-15', cloud(9.5, 500)), current: flight('2026-11-05', cloud(10)) }, () => {}),
    ).rejects.toBeInstanceOf(OffSiteError);
  });
});
