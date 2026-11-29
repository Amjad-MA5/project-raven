import { describe, expect, it } from 'vitest';
import { EXAMPLE_FLIGHTS } from './flights.ts';
import { stageResults } from './pipeline.ts';
import { findRisks } from './risks.ts';
import { exampleContract, exampleMeasurements } from './testData.ts';

describe('processing step results', () => {
  const boq = exampleContract();
  const set = exampleMeasurements();
  const risks = findRisks(boq, set);
  const r = stageResults(EXAMPLE_FLIGHTS, boq, set, risks);

  it('reports the numbers the bill is built on', () => {
    expect(r.read.params).toEqual({
      files: 3,
      mpx: (9_997 * 13_418 + 13_207 * 14_047 + 110_984 * 113_547) / 1e6,
      gb: (298_000_000 + 412_000_000 + 8_200_000_000) / 1e9,
    });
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
