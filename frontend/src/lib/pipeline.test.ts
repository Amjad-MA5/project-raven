import { describe, expect, it } from 'vitest';
import { EXAMPLE_FLIGHTS, LasHeaderError, parseLasHeader } from './lasHeader.ts';
import { stageResults } from './pipeline.ts';
import { findRisks } from './risks.ts';
import { exampleContract, exampleMeasurements } from './testData.ts';

/** A LAS 1.4 header as drone software writes it, with one coordinate-system record. */
function lasHeader({ wkt, points, year = 0, day = 0, format = 7 | 0x80 }: { wkt: string; points: number; year?: number; day?: number; format?: number }) {
  const buf = new ArrayBuffer(375 + 54 + wkt.length + 1);
  const v = new DataView(buf);
  const put = (o: number, s: string) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  put(0, 'LASF');
  v.setUint8(24, 1);
  v.setUint8(25, 4);
  put(26, 'Propeller');
  put(58, 'Propeller');
  v.setUint16(90, day, true);
  v.setUint16(92, year, true);
  v.setUint16(94, 375, true);
  v.setUint32(96, 375 + 54 + wkt.length + 1, true);
  v.setUint32(100, 1, true);
  v.setUint8(104, format);
  v.setUint16(105, 36, true);
  [391731.47, 389732.23, 5884465.34, 5881781.81, 41.71, -16.2].forEach((d, i) => v.setFloat64(179 + i * 8, d, true));
  v.setBigUint64(247, BigInt(points), true);
  put(375 + 2, 'LASF_Projection');
  v.setUint16(375 + 18, 2112, true);
  v.setUint16(375 + 20, wkt.length + 1, true);
  put(375 + 54, wkt);
  return buf;
}

describe('LAS/LAZ header', () => {
  it('reads count, bounds, format, software and coordinate system', () => {
    const wkt = 'PROJCS["ETRS89 / UTM zone 32N",GEOGCS["ETRS89"],AUTHORITY["EPSG","25832"]]';
    const f = parseLasHeader(lasHeader({ wkt, points: 143_130_027 }), 'K158_2026-01-15.laz', 1_101_998_383);
    expect(f).toMatchObject({
      version: '1.4', pointFormat: 7, compressed: true, pointCount: 143_130_027,
      software: 'Propeller', crsName: 'ETRS89 / UTM zone 32N', date: '2026-01-15',
    });
    expect(f.bounds).toEqual([389732.23, 5881781.81, -16.2, 391731.47, 5884465.34, 41.71]);
  });

  it('reports an unnamed coordinate system as missing', () => {
    const f = parseLasHeader(lasHeader({ wkt: 'PROJCS["unknown",GEOGCS["unknown"]]', points: 5 }), 'a.laz', 1);
    expect(f.crsName).toBe('');
  });

  it('takes the date from the header when the file name has none', () => {
    const f = parseLasHeader(lasHeader({ wkt: 'PROJCS["x"]', points: 5, year: 2026, day: 309, format: 7 }), 'flight.las', 1);
    expect(f.date).toBe('2026-11-05');
    expect(f.compressed).toBe(false);
  });

  it('refuses other files', () => {
    expect(() => parseLasHeader(new TextEncoder().encode('x'.repeat(400)).buffer, 'a.laz', 400)).toThrow(LasHeaderError);
  });
});

describe('processing step results', () => {
  const boq = exampleContract();
  const set = exampleMeasurements();
  const risks = findRisks(boq, set);
  const r = stageResults(EXAMPLE_FLIGHTS, boq, set, risks);

  it('reports the numbers the bill is built on', () => {
    expect(r.read.params.points).toBe(143_130_027 + 108_174_739);
    expect(r.align.params.offset).toBeCloseTo(1.2);
    expect(r.align.params.noise).toBeCloseTo(1.8);
    expect(r.ground.params.pct).toBe(97.6);
    expect(r.measure.params).toMatchObject({ rows: set.measurements.length, from: 0, to: 2800 });
    expect(r.match.params).toEqual({ matched: 11, all: 12, outside: 1 });
    expect(r.check.params).toEqual({
      critical: risks.filter((x) => x.severity === 'critical').length,
      warning: risks.filter((x) => x.severity === 'warning').length,
    });
  });

  it('lists what the detection step found: counted and linear elements', () => {
    const found = Object.fromEntries(r.detect.elements!.map((e) => [e.oz, e.total]));
    expect(Object.keys(found).sort()).toEqual(['03.0010', '03.0020', '04.0010']);
    expect(found['03.0020']).toBe(40);
  });
});
