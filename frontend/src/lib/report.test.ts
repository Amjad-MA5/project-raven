import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { makeFormat } from '../format.ts';
import { translator } from '../i18n.ts';
import { summarize } from './billing.ts';
import { exportItems, writeX31, writeX89, type ExportOptions } from './gaeb/exports.ts';
import { toMilli } from './numbers.ts';
import { printable, writeReportPdf } from './pdf/reportPdf.ts';
import { buildReport, CHECKS, compressRefs } from './report.ts';
import { findRisks, risksByMeasurement } from './risks.ts';
import { exampleContract, exampleMeasurements } from './testData.ts';

const boq = exampleContract();
const set = exampleMeasurements();
const risks = findRisks(boq, set);
const summary = summarize(boq, set, risks, risksByMeasurement(risks), {});
const base: ExportOptions = { format: 'X89', version: '3.3', basis: 'cumulative', number: '3', date: '2026-11-28' };

describe('report model', () => {
  for (const basis of ['cumulative', 'period'] as const) {
    it(`matches the X89 invoice on the ${basis} basis`, () => {
      const model = buildReport(boq, set, summary, risks, basis);
      const x89 = writeX89(boq, set, summary, { ...base, basis });
      expect(model.netCents).toBe(x89.netCents);
      expect(model.vatCents).toBe(x89.vatCents);
      // The summary lines add up to the net amount.
      expect(model.items.reduce((sum, i) => sum + i.amountCents, 0)).toBe(model.netCents);
      expect(model.groups.flatMap((g) => g.items)).toEqual(model.items);
    });
  }

  it('documents the same sections as the X31 takeoff', () => {
    const model = buildReport(boq, set, summary, risks, 'cumulative');
    const x31 = writeX31(boq, set, summary, { ...base, format: 'X31' });
    const exported = exportItems(summary, 'cumulative');
    for (const s of exported) {
      const item = model.items.find((i) => i.item.oz === s.oz)!;
      expect(item.rows.map((m) => m.id)).toEqual(s.included.map((m) => m.id));
      expect(toMilli(item.rows.reduce((sum, m) => sum + m.qtyCumulative, 0))).toBe(toMilli(s.cumulative));
      expect(x31).toContain(`ID="I_${s.oz}"`);
    }
    expect(model.rowsBilled).toBe(summary.totals.rowsIncluded);
  });

  it('accounts for every measured section, with a reason for each one left out', () => {
    const model = buildReport(boq, set, summary, risks, 'cumulative');
    expect(model.rowsBilled + model.leftOut.length).toBe(set.measurements.length);
    expect(model.leftOut.length).toBeGreaterThan(0);
    // In the example nothing is overridden, so every row left out has a risk that kept it out.
    for (const row of model.leftOut) expect(row.reasons.length).toBeGreaterThan(0);
    const notInContract = model.leftOut.filter((r) => !r.item);
    expect(notInContract.length).toBeGreaterThan(0);
    expect(notInContract.every((r) => r.reasons.some((x) => x.code === 'not_in_contract'))).toBe(true);
  });

  it('names a reviewer’s decision when no risk kept a row out', () => {
    const first = set.measurements.find((m) => summary.included.has(m.id))!;
    const held = summarize(boq, set, risks, risksByMeasurement(risks), { [first.id]: false });
    const model = buildReport(boq, set, held, risks, 'cumulative');
    const row = model.leftOut.find((r) => r.measurement.id === first.id)!;
    expect(row.reasons).toEqual([]);
  });

  it('lists every check with its findings, and the overview covers every section', () => {
    const model = buildReport(boq, set, summary, risks, 'cumulative');
    expect(model.checks.map((c) => c.code)).toEqual(CHECKS.map(([code]) => code));
    expect(model.checks.reduce((sum, c) => sum + c.count, 0)).toBe(risks.length);
    expect(model.overview.reduce((sum, l) => sum + l.sections.length, 0)).toBe(set.measurements.length);
    expect(model.methods.reduce((sum, m) => sum + m.sections, 0)).toBe(model.rowsBilled);
  });

  it('names the ATV of every billed item, as stated in the example', () => {
    const model = buildReport(boq, set, summary, risks, 'cumulative');
    const byOz = Object.fromEntries(model.items.map((i) => [i.item.oz, i.atv]));
    expect(byOz).toMatchObject({ '01.0010': '18300', '02.0010': '18315', '02.0030': '18317', '03.0020': '18306', '04.0010': '18318' });
    expect(model.standards.map((st) => st.code)).toEqual(['18300', '18306', '18315', '18317', '18318']);
    expect(model.standards.flatMap((st) => st.items).length).toBe(model.items.length);
  });
});

describe('evidence references', () => {
  it('joins runs of consecutive numbers', () => {
    expect(compressRefs(['K-01', 'K-02', 'K-03', 'K-05', 'K-06', 'K-09'])).toBe('K-01–K-03, K-05, K-06, K-09');
    expect(compressRefs(['Plan A', 'B-9', 'B-10'])).toBe('Plan A, B-9, B-10');
  });
});

describe('PDF documentation', () => {
  it('keeps text printable in Helvetica', () => {
    expect(printable('Böschungsfuß ± 3,2 m³ – 1.234,56 €')).toBe('Böschungsfuß ± 3,2 m³ – 1.234,56 €');
    expect(printable('≥ 5 → ok ✓')).toBe('>= 5 -> ok ?');
  });

  for (const lang of ['de', 'en'] as const) {
    it(`writes a document in ${lang === 'de' ? 'German' : 'English'}`, () => {
      const i18n = translator(lang);
      const model = buildReport(boq, set, summary, risks, 'cumulative');
      const bytes = writeReportPdf({ boq, set, model, number: '3', date: '2026-11-28', i18n, fmt: makeFormat(i18n.locale), compress: false });
      const raw = Buffer.from(bytes).toString('latin1');
      keep(`Aufmassdokumentation_${lang}.pdf`, bytes);
      expect(raw.startsWith('%PDF-')).toBe(true);
      const pages = raw.match(/\/Type \/Page\b/g)?.length ?? 0;
      expect(pages).toBeGreaterThanOrEqual(6);
      // Every billed item and every evidence sheet appears in the document.
      for (const item of model.items) expect(raw).toContain(`(${item.item.oz})`);
      // German terms in both languages; in English with the explanation in brackets.
      expect(raw).toContain('(Zusammenstellung)');
      expect(raw).toContain('(Regelwerk und Abrechnungsregeln)');
      // PDF strings escape brackets: the explanation "(summary by item)" is written as "(\(summary by item\))".
      if (lang === 'en') expect(raw).toContain('(\\(summary by item\\))');
      else expect(raw).not.toContain('summary by item');
      // The standard of every billed item is named.
      for (const st of model.standards) expect(raw).toContain(`(DIN ${st.code})`);
    });
  }
});

/** Set EXPORT_DIR to keep the generated files, e.g. to look at them. */
function keep(name: string, content: ArrayBuffer) {
  const dir = process.env.EXPORT_DIR;
  if (!dir) return;
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, name), Buffer.from(content));
}
