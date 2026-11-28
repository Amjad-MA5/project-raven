import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { billFromBundle, fmtStation } from './bill.ts';
import { loadBundleFromFiles, type SiteBundle } from './bundle.ts';

describe('billFromBundle', () => {
  it('formats stations as the exporter does', () => {
    expect(fmtStation(0)).toBe('0+000');
    expect(fmtStation(2732.68)).toBe('2+733');
    expect(fmtStation(1200)).toBe('1+200');
  });

  it('needs at least two flights', () => {
    const one = { flights: [{ id: 'a', date: 'a', dem: new Float32Array(1) }], quality: [] } as unknown as SiteBundle;
    expect(() => billFromBundle(one)).toThrow(/two flights/);
  });
});

const SITE = join(__dirname, '../../public/local-site');
describe.skipIf(!existsSync(join(SITE, 'site.json')))('real K158 bundle', () => {
  it('builds the same bill as the exporter', async () => {
    const b = await loadBundleFromFiles(readdirSync(SITE).map((n) => new File([readFileSync(join(SITE, n))], n)));
    const want = b.measurements!;
    const got = billFromBundle(b);
    expect(got.project).toEqual(want.project);
    expect(got.flights).toEqual(want.flights);
    expect(got.quality).toEqual(want.quality);
    expect(got.measurements.map((r) => r.id)).toEqual(want.measurements.map((r) => r.id));
    const bad: string[] = [];
    got.measurements.forEach((r, i) => {
      const w = want.measurements[i];
      const fields = ['oz', 'unit', 'stationFrom', 'stationTo', 'side', 'method', 'evidenceRef', 'status', 'note'] as const;
      for (const k of fields) if (r[k] !== w[k]) bad.push(`${r.id} ${k}: ${r[k]} vs ${w[k]}`);
      const tol = Math.max(0.5, 0.01 * Math.max(w.qtyPrevious, w.qtyCumulative)); // as grid.test.ts
      for (const k of ['qtyPrevious', 'qtyCumulative', 'qtyPeriod'] as const)
        if (Math.abs(r[k]! - w[k]!) > tol) bad.push(`${r.id} ${k}: ${r[k]} vs ${w[k]}`);
      if (Math.abs(r.uncertainty - w.uncertainty) > Math.max(0.5, 0.02 * w.uncertainty))
        bad.push(`${r.id} uncertainty: ${r.uncertainty} vs ${w.uncertainty}`);
    });
    expect(bad).toEqual([]);
  }, 180_000);
});
