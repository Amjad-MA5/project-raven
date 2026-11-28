import { describe, expect, it } from 'vitest';
import { canBill, summarize } from './billing.ts';
import { lineTotalCents } from './numbers.ts';
import { findRisks, risksByMeasurement } from './risks.ts';
import { exampleContract, exampleMeasurements } from './testData.ts';

const boq = exampleContract();
const set = exampleMeasurements();
const risks = findRisks(boq, set);
const byRow = risksByMeasurement(risks);
const codes = (oz?: string) => risks.filter((r) => !oz || r.oz === oz).map((r) => r.code);

describe('risk checks on the example data', () => {
  it('finds every planted problem', () => {
    expect(codes('01.0050')).toEqual(['not_in_contract']); // one risk for both sections
    expect(risks.find((r) => r.code === 'not_in_contract')!.measurementIds).toHaveLength(2);
    expect(risks.find((r) => r.code === 'negative_period')!.params.diff).toBeCloseTo(85.4);
    expect(codes('02.0010')).toContain('unit_mismatch');
    expect(codes('01.0030')).toEqual(expect.arrayContaining(['pipeline_check', 'over_contract']));
    expect(codes('02.0020')).toContain('pipeline_check');
    expect(codes('01.0020')).toEqual(expect.arrayContaining(['high_uncertainty', 'negative_period']));
    expect(codes('04.0010')).toContain('overlap');
    expect(codes('03.0010')).toContain('missing_evidence');
    expect(codes('02.0040')).toContain('period_mismatch');
    expect(codes('03.0020')).toContain('near_contract_limit');
  });

  it('raises nothing for the flight when alignment and coverage are within limits', () => {
    expect(codes()).not.toContain('alignment');
    expect(codes()).not.toContain('coverage');
  });

  it('warns about every volume when the flights do not line up', () => {
    const shifted = { ...set, quality: { alignmentOffsetM: 0.031, alignmentNoiseM: 0.01, coveragePct: 90 } };
    const flight = findRisks(boq, shifted).filter((r) => r.code === 'alignment' || r.code === 'coverage');
    expect(flight.map((r) => r.code)).toEqual(['alignment', 'coverage']);
    const volumeRows = set.measurements.filter((m) => m.unit === 'm3' && m.oz !== '01.0050').length;
    expect(flight[0].measurementIds).toHaveLength(volumeRows);
  });

  it('bills counted items in whole pieces only', () => {
    const row = set.measurements.find((m) => m.oz === '03.0020')!;
    const broken = { ...set, measurements: set.measurements.map((m) => (m === row ? { ...m, qtyCumulative: 2.5 } : m)) };
    const found = findRisks(boq, broken).filter((r) => r.code === 'fractional_count');
    expect(found).toHaveLength(1);
    expect(found[0]).toMatchObject({ severity: 'critical', measurementIds: [row.id], params: { value: 2.5 } });
    expect(canBill(risksByMeasurement(findRisks(boq, broken)).get(row.id))).toBe(false);
  });

  it('warns when the processing measured a row by another ATV than its item falls under', () => {
    expect(codes()).not.toContain('atv_mismatch'); // the example states the right standard for every row
    const row = set.measurements.find((m) => m.oz === '02.0030')!;
    const other = { ...set, measurements: set.measurements.map((m) => (m === row ? { ...m, atv: '18315' } : m)) };
    const found = findRisks(boq, other).filter((r) => r.code === 'atv_mismatch');
    expect(found).toHaveLength(1);
    expect(found[0]).toMatchObject({ severity: 'warning', params: { declared: '18315', expected: '18317' } });
  });

  it('sorts critical risks first', () => {
    const order = risks.map((r) => r.severity);
    expect(order.indexOf('warning')).toBeGreaterThan(order.lastIndexOf('critical'));
  });
});

describe('billing decisions', () => {
  const summary = summarize(boq, set, risks, byRow, {});

  it('leaves out rows with critical risks and rows the pipeline wants checked', () => {
    for (const m of set.measurements) {
      const rowRisks = byRow.get(m.id) ?? [];
      const expected = m.status === 'ok' && !rowRisks.some((r) => r.severity === 'critical');
      expect(summary.included.has(m.id)).toBe(expected);
    }
    expect(summary.unmatched.map((s) => s.oz)).toEqual(['01.0050']);
  });

  it('lets a reviewer bill a checked row, but never one outside the contract', () => {
    const checked = set.measurements.find((m) => m.status === 'check')!;
    const outside = set.measurements.find((m) => m.oz === '01.0050')!;
    expect(canBill(byRow.get(outside.id))).toBe(false);
    const overridden = summarize(boq, set, risks, byRow, { [checked.id]: true, [outside.id]: true });
    expect(overridden.included.has(checked.id)).toBe(true);
    expect(overridden.included.has(outside.id)).toBe(false);
  });

  it('prices each item from its quantities, and the period as the difference', () => {
    for (const s of summary.items) {
      expect(s.cumulativeCents).toBe(lineTotalCents(s.cumulative, s.item!.unitPrice));
      expect(s.periodCents).toBe(s.cumulativeCents - s.previousCents);
    }
    const total = summary.items.reduce((sum, s) => sum + s.periodCents, 0);
    expect(summary.totals.periodCents).toBe(total);
  });
});
