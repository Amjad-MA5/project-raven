/**
 * What the PDF documentation of a takeoff contains, worked out from the bill: what is billed per
 * item and road section, what was left out and why, how it was measured, and which checks ran.
 *
 * Under VOB/B §14(1) an invoice must be verifiable and come with the quantity calculations and
 * other documents that prove type and extent of the work; this is that statement, for people,
 * next to the X31 and X89 files for software. Each item names the ATV (VOB/C) it is measured by. Plain data, so it can be tested without drawing;
 * pdf/reportPdf.ts lays it out.
 */
import type { BillingSummary, ItemSummary } from './billing.ts';
import { invoiceTotals, itemAmountCents, type QuantityBasis } from './gaeb/exports.ts';
import { atvOf, standardsInBill, type StandardInBill } from './norms.ts';
import type { ContractBoQ, ContractItem, Measurement, MeasurementSet, Risk, RiskCode, Severity } from './types.ts';

export interface ReportItem {
  summary: ItemSummary;
  item: ContractItem;
  /** Billed sections, in station order. */
  rows: Measurement[];
  /** Amount on the chosen basis, as on the X89 invoice. */
  amountCents: number;
  /** The ATV (VOB/C trade standard) whose section 5 the item is measured by, e.g. "18317". */
  atv: string;
}

/** A section of the contract bill (e.g. "01 Earthworks") with its billed items. */
export interface ReportGroup {
  number: string;
  label: string;
  items: ReportItem[];
}

/** A measured section that is not in this bill, with the risks that kept it out; none means the reviewer took it out. */
export interface LeftOutRow {
  measurement: Measurement;
  item?: ContractItem;
  reasons: Risk[];
}

/** One line of the station overview: an item and all its measured sections, billed or not. */
export interface OverviewLine {
  oz: string;
  item?: ContractItem;
  sections: { measurement: Measurement; billed: boolean }[];
}

export interface CheckResult {
  code: RiskCode;
  severity: Severity;
  /** Number of findings; 0 means the check passed. */
  count: number;
}

export interface ReportModel {
  basis: QuantityBasis;
  groups: ReportGroup[];
  items: ReportItem[];
  leftOut: LeftOutRow[];
  overview: OverviewLine[];
  methods: { method: string; items: number; sections: number }[];
  evidence: string[];
  checks: CheckResult[];
  /** The ATVs of the billed items, with the items each covers. */
  standards: StandardInBill[];
  stations: { from: number; to: number };
  rowsBilled: number;
  rowsMeasured: number;
  netCents: number;
  vatCents: number;
  /** Cumulative interim billing: what the billed sections were worth at the previous flight, and to date. */
  previousCents: number;
  cumulativeCents: number;
}

/** Every check the bill runs, in the order the documentation lists them, with the severity it reports. */
export const CHECKS: [RiskCode, Severity][] = [
  ['not_in_contract', 'critical'],
  ['unit_mismatch', 'critical'],
  ['invalid_values', 'critical'],
  ['fractional_count', 'critical'],
  ['atv_mismatch', 'warning'],
  ['pipeline_check', 'warning'],
  ['high_uncertainty', 'warning'],
  ['negative_period', 'warning'],
  ['overlap', 'warning'],
  ['missing_evidence', 'warning'],
  ['period_mismatch', 'warning'],
  ['over_contract', 'warning'],
  ['near_contract_limit', 'info'],
  ['alignment', 'warning'],
  ['coverage', 'warning'],
];

/** Risks that keep a section out of the bill by default. */
const keepsOut = (r: Risk) => r.severity === 'critical' || r.code === 'pipeline_check';

const byStation = (a: Measurement, b: Measurement) => a.stationFrom - b.stationFrom || a.side.localeCompare(b.side);

const natural = new Intl.Collator('en', { numeric: true }).compare;

export function buildReport(
  boq: ContractBoQ,
  set: MeasurementSet,
  summary: BillingSummary,
  risks: Risk[],
  basis: QuantityBasis,
): ReportModel {
  // Items with billed sections, under the contract section they belong to, in bill order.
  const items: ReportItem[] = [];
  const groups: ReportGroup[] = [];
  for (const s of summary.items) {
    if (!s.item || s.included.length === 0) continue;
    const entry: ReportItem = {
      summary: s,
      item: s.item,
      rows: [...s.included].sort(byStation),
      amountCents: itemAmountCents(s, basis),
      atv: atvOf(s),
    };
    items.push(entry);
    const number = s.categories.map((c) => c.rnoPart).filter(Boolean).join('.');
    const label = s.categories[s.categories.length - 1]?.label ?? '';
    const last = groups[groups.length - 1];
    if (last && last.number === number) last.items.push(entry);
    else groups.push({ number, label, items: [entry] });
  }

  const all = [...summary.items, ...summary.unmatched];
  const leftOut: LeftOutRow[] = all.flatMap((s) =>
    s.rows
      .filter((m) => !summary.included.has(m.id))
      .map((m) => ({
        measurement: m,
        item: s.item,
        reasons: s.risks.filter((r) => keepsOut(r) && r.measurementIds.includes(m.id)),
      })),
  );

  const overview: OverviewLine[] = all.map((s) => ({
    oz: s.oz,
    item: s.item,
    sections: s.rows.map((m) => ({ measurement: m, billed: summary.included.has(m.id) })),
  }));

  const billedRows = items.flatMap((i) => i.rows);
  const methodMap = new Map<string, { items: Set<string>; sections: number }>();
  for (const m of billedRows) {
    const key = m.method.trim();
    const entry = methodMap.get(key) ?? { items: new Set<string>(), sections: 0 };
    entry.items.add(m.oz);
    entry.sections++;
    methodMap.set(key, entry);
  }
  const methods = [...methodMap.entries()]
    .map(([method, e]) => ({ method, items: e.items.size, sections: e.sections }))
    .sort((a, b) => b.sections - a.sections);

  const evidence = [...new Set(billedRows.map((m) => m.evidenceRef).filter((r): r is string => !!r))].sort(natural);

  const checks: CheckResult[] = CHECKS.map(([code, severity]) => ({
    code,
    severity,
    count: risks.filter((r) => r.code === code).length,
  }));

  const measured = set.measurements;
  const stations = measured.length
    ? { from: Math.min(...measured.map((m) => m.stationFrom)), to: Math.max(...measured.map((m) => m.stationTo)) }
    : { from: 0, to: 0 };

  const { netCents, vatCents } = invoiceTotals(boq, summary, basis);
  return {
    basis,
    groups,
    items,
    leftOut,
    overview,
    methods,
    evidence,
    checks,
    standards: standardsInBill(items.map((i) => i.summary)),
    stations,
    rowsBilled: billedRows.length,
    rowsMeasured: measured.length,
    netCents,
    vatCents,
    previousCents: summary.totals.previousCents,
    cumulativeCents: summary.totals.cumulativeCents,
  };
}

/**
 * Evidence references, with runs of consecutive numbers joined: K-01, K-02, K-03, K-05 → "K-01–K-03, K-05".
 * References without a trailing number are listed as they are.
 */
export function compressRefs(refs: string[]): string {
  const parts: string[] = [];
  let run: { prefix: string; width: number; start: number; end: number } | null = null;
  const flush = () => {
    if (!run) return;
    const num = (n: number) => `${run!.prefix}${String(n).padStart(run!.width, '0')}`;
    parts.push(run.start === run.end ? num(run.start) : run.end === run.start + 1 ? `${num(run.start)}, ${num(run.end)}` : `${num(run.start)}–${num(run.end)}`);
    run = null;
  };
  for (const ref of refs) {
    const m = /^(.*?)(\d+)$/.exec(ref);
    if (!m) {
      flush();
      parts.push(ref);
      continue;
    }
    const [, prefix, digits] = m;
    const n = Number(digits);
    if (run && run.prefix === prefix && run.width === digits.length && n === run.end + 1) run.end = n;
    else {
      flush();
      run = { prefix, width: digits.length, start: n, end: n };
    }
  }
  flush();
  return parts.join(', ');
}
