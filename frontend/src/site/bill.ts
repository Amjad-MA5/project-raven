/**
 * The bill (Raven's measurement set) built in the browser from a site bundle: the same rows
 * abhay_core/analysis/export_site_bundle.py writes to measurements.json.
 */
import type { Measurement, MeasurementSet, MeasureStatus } from '../lib/types.ts';
import type { Flight, SiteBundle } from './bundle.ts';
import { bundleFootprint, sectionCells, sectionQuantities } from './grid.ts';

const SECTION_M = 200;
const VOL = 'DGM-Differenz 1 m, getrennt an EP/OKD';
const AREA = 'Fläche nach Schichtstatus (±5 cm)';
const THIN = 'Schichten von 4–6 cm liegen unter der Höhenauflösung von ±5 cm';
const ITEMS: [oz: string, unit: string, method: string, status: MeasureStatus, note: string][] = [
  ['01.0020', 'm3', VOL, 'ok', ''],
  ['01.0030', 'm3', VOL, 'ok', ''],
  ['01.0040', 'm2', AREA, 'ok', ''],
  ['02.0020', 'm2', AREA, 'ok', ''],
  ['02.0030', 'm2', AREA, 'check', THIN],
  ['02.0040', 'm2', AREA, 'check', THIN],
];
const OFF_AXIS = 'außerhalb der Hauptachse (Einmündungen)';

const round = (x: number, d: number) => Math.round(x * 10 ** d) / 10 ** d;

export const fmtStation = (s: number) => `${Math.floor(s / 1000)}+${String(Math.round(s % 1000)).padStart(3, '0')}`;

export function billFromBundle(b: SiteBundle): MeasurementSet {
  const n = b.flights.length;
  if (n < 2) throw new Error(`a bill needs at least two flights, the bundle has ${n}`);
  // the flights sectionQuantities measures between; with two, previous is the baseline
  const [first, prev, cur] = [b.flights[0], b.flights[n - 2], b.flights[n - 1]];
  const pair = (a: Flight, c: Flight) => {
    const q = b.quality.find((e) => e.from === a.id && e.to === c.id);
    if (!q) throw new Error(`the bundle has no flight-pair quality for ${a.id} → ${c.id}`);
    return q;
  };
  pair(first, cur); // sectionQuantities would take a missing bias as 0
  if (prev !== first) pair(first, prev);
  const q = pair(prev, cur);

  const length = b.design.axis[b.design.axis.length - 1][2];
  const groups: [number, number, string][] = [];
  for (let k = 0; k <= Math.floor(length / SECTION_M); k++) groups.push([k * SECTION_M, Math.min((k + 1) * SECTION_M, length), '']);
  // Raven needs station_to > station_from and flags overlapping rows: a nominal 1 m just past the axis end
  groups.push([length, length + 1, OFF_AXIS]);

  const foot = bundleFootprint(b);
  const rows: Measurement[] = [];
  groups.forEach(([from, to, gnote], k) => {
    if (!sectionCells(b.grid, b.design.axis, foot, from, to).some(Boolean)) return;
    const s = sectionQuantities(b, from, to);
    for (const [oz, unit, method, status, note] of ITEMS) {
      const { previous, cumulative, uncertainty } = s[oz];
      rows.push({
        id: `${oz}-${String(k).padStart(3, '0')}`, oz, unit,
        stationFrom: round(from, 1), stationTo: round(to, 1), side: 'B',
        qtyPrevious: round(previous, 3), qtyCumulative: round(cumulative, 3), qtyPeriod: round(cumulative - previous, 3),
        uncertainty: round(uncertainty, 3), method,
        evidenceRef: `Site ${fmtStation(from)}–${fmtStation(to)}`,
        status: gnote ? 'check' : status, note: gnote || note || undefined,
      });
    }
  });
  return {
    project: { ...b.project },
    flights: { previous: prev.date, current: cur.date },
    quality: { alignmentOffsetM: round(q.biasM, 4), alignmentNoiseM: round(q.nmadM, 4), coveragePct: round(q.coveragePct, 1) },
    measurements: rows,
    source: 'browser-processing',
  };
}
