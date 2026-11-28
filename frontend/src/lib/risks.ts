/**
 * Checks on the measured quantities before they are billed. Each check is deterministic and
 * explains itself through its code and parameters; the wording lives in i18n.ts.
 *
 * Critical risks keep a row out of the bill by default (it cannot be billed as it stands);
 * warnings ask for a look; information needs no action.
 */
import { flattenItems } from './gaeb/readBoQ.ts';
import { atvForItem, isCountUnit } from './norms.ts';
import { sameUnit } from './numbers.ts';
import type { ContractBoQ, Measurement, MeasurementSet, Risk, RiskCode, Severity } from './types.ts';

/** Contract quantity may be exceeded by this share before VOB/B §2(3) lets either side ask for a new price. */
export const CONTRACT_TOLERANCE = 0.1;
/** Uncertainty above this share of the quantity needs a check before billing. */
export const UNCERTAINTY_LIMIT = 0.05;
/** Height offset and noise between the flights that volumes can tolerate, in metres. */
export const ALIGNMENT_OFFSET_LIMIT_M = 0.02;
export const ALIGNMENT_NOISE_LIMIT_M = 0.03;
/** Share of the design area the flights should cover, in percent. */
export const COVERAGE_LIMIT_PCT = 95;

const EPS = 0.0005;

function risk(code: RiskCode, severity: Severity, ids: string[], params: Risk['params'] = {}, oz?: string): Risk {
  return { id: `${code}:${oz ?? ''}:${ids.join(',')}`, code, severity, oz, measurementIds: ids, params };
}

const rangesOverlap = (a: Measurement, b: Measurement) =>
  Math.max(a.stationFrom, b.stationFrom) < Math.min(a.stationTo, b.stationTo) - EPS &&
  (a.side === b.side || a.side === 'B' || b.side === 'B');

const valid = (m: Measurement) =>
  m.oz !== '' &&
  m.stationTo > m.stationFrom &&
  m.qtyCumulative >= 0 &&
  m.qtyPrevious >= 0 &&
  m.uncertainty >= 0;

export function findRisks(boq: ContractBoQ, set: MeasurementSet): Risk[] {
  const flat = flattenItems(boq);
  const items = new Map(flat.map(({ item }) => [item.oz, item]));
  const atvs = new Map(flat.map(({ item, categories }) => [item.oz, atvForItem(item, categories)]));
  const risks: Risk[] = [];
  const billable: Measurement[] = [];
  const outside = new Map<string, string[]>();

  for (const m of set.measurements) {
    if (!valid(m)) {
      risks.push(risk('invalid_values', 'critical', [m.id], {}, m.oz));
      continue;
    }
    const item = items.get(m.oz);
    if (!item) {
      outside.set(m.oz, [...(outside.get(m.oz) ?? []), m.id]);
      continue;
    }
    if (!sameUnit(m.unit, item.unit)) {
      risks.push(risk('unit_mismatch', 'critical', [m.id], { measured: m.unit, contract: item.unit }, m.oz));
      continue;
    }
    // Counted items are billed in whole pieces (Abrechnung nach Anzahl).
    const fraction = [m.qtyCumulative, m.qtyPrevious].find((q) => Math.abs(q - Math.round(q)) > EPS);
    if (isCountUnit(item.unit) && fraction !== undefined) {
      risks.push(risk('fractional_count', 'critical', [m.id], { value: fraction, unit: item.unit }, m.oz));
      continue;
    }
    billable.push(m);
    // Section 5 of the item's ATV says how it is measured; the processing states which one it used.
    const expected = atvs.get(m.oz)!;
    if (m.atv && expected !== '18299' && m.atv !== expected) {
      risks.push(risk('atv_mismatch', 'warning', [m.id], { declared: m.atv, expected }, m.oz));
    }
    if (m.status === 'check') {
      risks.push(risk('pipeline_check', 'warning', [m.id], { note: m.note ?? '' }, m.oz));
    }
    if (m.qtyCumulative > 0 && m.uncertainty / m.qtyCumulative > UNCERTAINTY_LIMIT) {
      risks.push(risk('high_uncertainty', 'warning', [m.id], {
        pct: Math.round((m.uncertainty / m.qtyCumulative) * 1000) / 10,
        uncertainty: m.uncertainty,
        unit: m.unit,
      }, m.oz));
    }
    if (m.qtyCumulative < m.qtyPrevious - EPS) {
      risks.push(risk('negative_period', 'warning', [m.id], { diff: m.qtyPrevious - m.qtyCumulative, unit: m.unit }, m.oz));
    }
    if (!m.evidenceRef) {
      risks.push(risk('missing_evidence', 'warning', [m.id], {}, m.oz));
    }
    if (m.qtyPeriod !== undefined && Math.abs(m.qtyPeriod - (m.qtyCumulative - m.qtyPrevious)) > EPS) {
      risks.push(risk('period_mismatch', 'warning', [m.id], {
        stated: m.qtyPeriod,
        computed: m.qtyCumulative - m.qtyPrevious,
        unit: m.unit,
      }, m.oz));
    }
  }

  // One risk per item number missing from the contract, covering all its sections.
  for (const [oz, ids] of outside) risks.push(risk('not_in_contract', 'critical', ids, {}, oz));

  // Per contract item: sections measured twice, and the total against the contract quantity.
  const byItem = new Map<string, Measurement[]>();
  for (const m of billable) byItem.set(m.oz, [...(byItem.get(m.oz) ?? []), m]);
  for (const [oz, rows] of byItem) {
    const sorted = [...rows].sort((a, b) => a.stationFrom - b.stationFrom);
    for (let i = 0; i < sorted.length; i++) {
      for (let j = i + 1; j < sorted.length && sorted[j].stationFrom < sorted[i].stationTo; j++) {
        if (rangesOverlap(sorted[i], sorted[j])) {
          risks.push(risk('overlap', 'warning', [sorted[i].id, sorted[j].id], {
            from: Math.max(sorted[i].stationFrom, sorted[j].stationFrom),
            to: Math.min(sorted[i].stationTo, sorted[j].stationTo),
          }, oz));
        }
      }
    }
    const item = items.get(oz)!;
    const total = rows.reduce((sum, m) => sum + m.qtyCumulative, 0);
    if (item.qty > 0 && total > item.qty + EPS) {
      const share = total / item.qty;
      const params = { pct: Math.round(share * 1000) / 10, total, contract: item.qty, unit: item.unit };
      const ids = rows.map((m) => m.id);
      risks.push(
        share > 1 + CONTRACT_TOLERANCE
          ? risk('over_contract', 'warning', ids, params, oz)
          : risk('near_contract_limit', 'info', ids, params, oz),
      );
    }
  }

  // Whole flight: volumes depend on how well the two flights line up, and on what they cover.
  const q = set.quality ?? {};
  const offset = Math.abs(q.alignmentOffsetM ?? 0);
  const noise = q.alignmentNoiseM ?? 0;
  if (offset > ALIGNMENT_OFFSET_LIMIT_M || noise > ALIGNMENT_NOISE_LIMIT_M) {
    const volumeIds = billable.filter((m) => sameUnit(m.unit, 'm3')).map((m) => m.id);
    risks.push(risk('alignment', 'warning', volumeIds, { offsetCm: offset * 100, noiseCm: noise * 100 }));
  }
  if (q.coveragePct !== undefined && q.coveragePct < COVERAGE_LIMIT_PCT) {
    risks.push(risk('coverage', 'warning', [], { pct: q.coveragePct }));
  }

  const order: Record<Severity, number> = { critical: 0, warning: 1, info: 2 };
  return risks.sort((a, b) => order[a.severity] - order[b.severity] || (a.oz ?? '').localeCompare(b.oz ?? ''));
}

/** Risks about a whole item or the whole flight; shown on the item, not repeated on every section. */
const ITEM_OR_FLIGHT: ReadonlySet<RiskCode> = new Set(['over_contract', 'near_contract_limit', 'alignment', 'coverage']);

/** Risks by the measurement rows they concern, leaving out item- and flight-level ones. */
export function risksByMeasurement(risks: Risk[]): Map<string, Risk[]> {
  const map = new Map<string, Risk[]>();
  for (const r of risks) {
    if (ITEM_OR_FLIGHT.has(r.code)) continue;
    for (const id of r.measurementIds) map.set(id, [...(map.get(id) ?? []), r]);
  }
  return map;
}
