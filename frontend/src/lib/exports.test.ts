import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { JSDOM } from 'jsdom';
import { describe, expect, it } from 'vitest';
import { summarize } from './billing.ts';
import { exportItems, exportFileName, missingAddressFields, takeoffRow, writeCsv, writeX31, writeX89, type ExportOptions } from './gaeb/exports.ts';
import { lineTotalCents, toMilli } from './numbers.ts';
import { findRisks, risksByMeasurement } from './risks.ts';
import { exampleContract, exampleMeasurements } from './testData.ts';

const boq = exampleContract();
const set = exampleMeasurements();
const risks = findRisks(boq, set);
const summary = summarize(boq, set, risks, risksByMeasurement(risks), {});
const base: ExportOptions = { format: 'X31', version: '3.3', basis: 'cumulative', number: '3', date: '2026-11-28' };

const parse = (xml: string) => new new JSDOM('').window.DOMParser().parseFromString(xml, 'application/xml');
const all = (doc: Document, name: string) => Array.from(doc.getElementsByTagNameNS('*', name));

/** Set EXPORT_DIR to keep the generated files, e.g. to validate them with other tools. */
function keep(name: string, content: string) {
  const dir = process.env.EXPORT_DIR;
  if (!dir) return;
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, name), content, 'utf-8');
}

describe('X31 quantity takeoff', () => {
  for (const version of ['3.3', '3.2'] as const) {
    for (const basis of ['cumulative', 'period'] as const) {
      it(`writes version ${version}, ${basis}`, () => {
        const xml = writeX31(boq, set, summary, { ...base, version, basis });
        keep(`X31_${version}_${basis}.X31`, xml);
        const doc = parse(xml);
        expect(doc.documentElement.namespaceURI).toBe(`http://www.gaeb.de/GAEB_DA_XML/DA31/${version}`);
        expect(all(doc, 'DP')[0].textContent).toBe('31');
        const items = all(doc, 'Item');
        const expected = exportItems(summary, basis);
        expect(items).toHaveLength(expected.length);
        for (const s of expected) {
          const item = items.find((i) => i.getAttribute('ID') === `I_${s.oz}`)!;
          const qty = basis === 'cumulative' ? s.cumulative : s.period;
          expect(item.getElementsByTagNameNS('*', 'Qty')[0].textContent).toBe((toMilli(qty) / 1000).toFixed(3));
          const rows = Array.from(item.getElementsByTagNameNS('*', 'QTakeoff')).map((q) => q.getAttribute('Row')!);
          expect(rows.length).toBeGreaterThan(0);
          for (const row of rows) expect(row.length).toBeLessThanOrEqual(80);
          // The rows add up to the item quantity.
          const sum = rows.reduce((acc, r) => acc + toMilli(Number(r.split(' = ')[1].split(' ')[0].replace(',', '.'))), 0);
          expect(sum).toBe(toMilli(qty));
        }
      });
    }
  }

  it('leaves out rows that are not billed', () => {
    const doc = parse(writeX31(boq, set, summary, base));
    const ids = all(doc, 'Item').map((i) => i.getAttribute('ID'));
    expect(ids).not.toContain('I_01.0050'); // not in the contract
    const checked = set.measurements.find((m) => m.status === 'check')!;
    const item = all(doc, 'Item').find((i) => i.getAttribute('ID') === `I_${checked.oz}`)!;
    const rows = Array.from(item.getElementsByTagNameNS('*', 'QTakeoff')).map((q) => q.getAttribute('Row'));
    expect(rows).not.toContain(takeoffRow(checked, checked.qtyCumulative, checked.unit));
    expect(rows.length).toBe(summary.items.find((s) => s.oz === checked.oz)!.included.length);
  });
});

describe('X89 invoice', () => {
  for (const version of ['3.3', '3.2'] as const) {
    for (const basis of ['cumulative', 'period'] as const) {
      it(`writes version ${version}, ${basis}, with each line equal to quantity times unit price`, () => {
        const { xml, netCents, vatCents } = writeX89(boq, set, summary, { ...base, format: 'X89', version, basis });
        keep(`X89_${version}_${basis}.X89`, xml);
        const doc = parse(xml);
        expect(doc.documentElement.namespaceURI).toBe(`http://www.gaeb.de/GAEB_DA_XML/DA89/${version}`);
        let sum = 0;
        for (const item of all(doc, 'Item')) {
          const get = (n: string) => item.getElementsByTagNameNS('*', n)[0].textContent!;
          const it = Math.round(Number(get('IT')) * 100);
          expect(it).toBe(lineTotalCents(Number(get('Qty')), Number(get('UP'))));
          sum += it;
        }
        expect(sum).toBe(netCents);
        expect(vatCents).toBe(Math.round(netCents * 0.19));
        const totals = all(doc, 'BoQInfo')[0].getElementsByTagNameNS('*', 'Totals')[0];
        expect(totals.getElementsByTagNameNS('*', 'Total')[0].textContent).toBe((netCents / 100).toFixed(2));
      });
    }
  }
});

describe('CSV and file names', () => {
  it('lists every row with its decision', () => {
    const csv = writeCsv(summary);
    keep('Aufmass.csv', csv);
    expect(csv.charCodeAt(0)).toBe(0xfeff); // byte-order mark, so Excel reads UTF-8
    const lines = csv.slice(1).trim().split('\r\n');
    expect(lines).toHaveLength(set.measurements.length + 1);
    expect(lines[0].startsWith('OZ;Kurztext;Einheit')).toBe(true);
  });

  it('names files after project, kind, number and date', () => {
    expect(exportFileName(boq, set, { ...base, format: 'X89' })).toBe('24-0698_Rechnung_3_2026-11-28.X89');
    expect(exportFileName(boq, set, { ...base, format: 'CSV' })).toBe('24-0698_Aufmass_3_2026-11-28.csv');
  });

  it('reports incomplete addresses', () => {
    expect(missingAddressFields(boq.owner)).toEqual([]);
    expect(missingAddressFields({ name: 'A', city: 'B' })).toEqual(['street', 'postcode']);
  });
});
