/**
 * Which measured rows go into the bill, and what they add up to per contract item.
 *
 * A row is billed unless it has a critical risk or the pipeline asked for a check on site;
 * the reviewer can override either way. Amounts follow cumulative interim billing: each item's
 * total to date and previous total are priced separately, and the period is the difference.
 */
import { flattenItems } from './gaeb/readBoQ.ts';
import { lineTotalCents } from './numbers.ts';
import type { ContractBoQ, ContractCategory, ContractItem, Measurement, MeasurementSet, Risk, RiskCode } from './types.ts';

export type Overrides = Record<string, boolean>;

export const periodQty = (m: Measurement): number => m.qtyCumulative - m.qtyPrevious;

export function includedByDefault(m: Measurement, rowRisks: Risk[] | undefined): boolean {
  return m.status !== 'check' && !(rowRisks ?? []).some((r) => r.severity === 'critical');
}

/** Risks no reviewer can override: no contract item, the wrong unit, unusable values, part of a piece. */
const BLOCKING: ReadonlySet<RiskCode> = new Set(['not_in_contract', 'unit_mismatch', 'invalid_values', 'fractional_count']);

/** Rows that cannot be billed even when a reviewer wants them. */
export function canBill(rowRisks: Risk[] | undefined): boolean {
  return !(rowRisks ?? []).some((r) => BLOCKING.has(r.code));
}

export interface ItemSummary {
  oz: string;
  item?: ContractItem;
  categories: ContractCategory[];
  unit: string;
  rows: Measurement[];
  included: Measurement[];
  previous: number;
  cumulative: number;
  period: number;
  uncertainty: number;
  previousCents: number;
  cumulativeCents: number;
  periodCents: number;
  /** Total to date as a share of the contract quantity; null without a contract quantity. */
  shareOfContract: number | null;
  risks: Risk[];
}

export interface BillingSummary {
  items: ItemSummary[];
  /** Measured items that are not in the contract. */
  unmatched: ItemSummary[];
  included: Set<string>;
  totals: {
    previousCents: number;
    cumulativeCents: number;
    periodCents: number;
    rowsIncluded: number;
    rowsExcluded: number;
    itemsBilled: number;
  };
}

export function isIncluded(m: Measurement, rowRisks: Risk[] | undefined, overrides: Overrides): boolean {
  if (!canBill(rowRisks)) return false;
  return overrides[m.id] ?? includedByDefault(m, rowRisks);
}

export function summarize(
  boq: ContractBoQ,
  set: MeasurementSet,
  risks: Risk[],
  byRow: Map<string, Risk[]>,
  overrides: Overrides,
): BillingSummary {
  const rowsByOz = new Map<string, Measurement[]>();
  for (const m of set.measurements) rowsByOz.set(m.oz, [...(rowsByOz.get(m.oz) ?? []), m]);
  const ozById = new Map(set.measurements.map((m) => [m.id, m.oz]));
  const risksByOz = new Map<string, Risk[]>();
  for (const r of risks) {
    const ozs = new Set([r.oz, ...r.measurementIds.map((id) => ozById.get(id))]);
    for (const oz of ozs) if (oz) risksByOz.set(oz, [...(risksByOz.get(oz) ?? []), r]);
  }
  const included = new Set(set.measurements.filter((m) => isIncluded(m, byRow.get(m.id), overrides)).map((m) => m.id));

  const build = (oz: string, rows: Measurement[], item: ContractItem | undefined, categories: ContractCategory[]): ItemSummary => {
    const inBill = rows.filter((m) => included.has(m.id)).sort((a, b) => a.stationFrom - b.stationFrom || a.side.localeCompare(b.side));
    const previous = inBill.reduce((s, m) => s + m.qtyPrevious, 0);
    const cumulative = inBill.reduce((s, m) => s + m.qtyCumulative, 0);
    const previousCents = item ? lineTotalCents(previous, item.unitPrice) : 0;
    const cumulativeCents = item ? lineTotalCents(cumulative, item.unitPrice) : 0;
    return {
      oz,
      item,
      categories,
      unit: item?.unit ?? rows[0]?.unit ?? '',
      rows: [...rows].sort((a, b) => a.stationFrom - b.stationFrom || a.side.localeCompare(b.side)),
      included: inBill,
      previous,
      cumulative,
      period: cumulative - previous,
      uncertainty: inBill.reduce((s, m) => s + m.uncertainty, 0),
      previousCents,
      cumulativeCents,
      periodCents: cumulativeCents - previousCents,
      shareOfContract: item && item.qty > 0 ? cumulative / item.qty : null,
      risks: risksByOz.get(oz) ?? [],
    };
  };

  const contractOz = new Set<string>();
  const items: ItemSummary[] = [];
  for (const { item, categories } of flattenItems(boq)) {
    contractOz.add(item.oz);
    const rows = rowsByOz.get(item.oz);
    if (rows?.length) items.push(build(item.oz, rows, item, categories));
  }
  const unmatched = [...rowsByOz.entries()]
    .filter(([oz]) => !contractOz.has(oz))
    .map(([oz, rows]) => build(oz, rows, undefined, []));

  const sum = (key: 'previousCents' | 'cumulativeCents' | 'periodCents') => items.reduce((s, i) => s + i[key], 0);
  return {
    items,
    unmatched,
    included,
    totals: {
      previousCents: sum('previousCents'),
      cumulativeCents: sum('cumulativeCents'),
      periodCents: sum('periodCents'),
      rowsIncluded: included.size,
      rowsExcluded: set.measurements.length - included.size,
      itemsBilled: items.filter((i) => i.included.length > 0).length,
    },
  };
}
