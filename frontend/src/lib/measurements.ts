/**
 * Reads the measured quantities the processing pipeline produces, as JSON or CSV.
 * The file format (snake_case, one row per contract item and road section) is described in the
 * README. A file with structural errors is refused as a whole, with the rows at fault.
 */
import type { Measurement, MeasurementSet, MeasureStatus, Side } from './types.ts';

export class MeasurementReadError extends Error {
  constructor(public readonly code: string, public readonly rows: string[] = []) {
    super(code);
  }
}

type Raw = Record<string, unknown>;

const SIDES: Record<string, Side> = {
  l: 'L', left: 'L', links: 'L', li: 'L',
  r: 'R', right: 'R', rechts: 'R', re: 'R',
  b: 'B', both: 'B', beidseitig: 'B', full: 'B', '': 'B',
};

const STATUSES: Record<string, MeasureStatus> = {
  ok: 'ok', '': 'ok', billable: 'ok',
  check: 'check', review: 'check', 'prüfen': 'check', pruefen: 'check',
};

/** A number from JSON or CSV; with decimal commas, "1.234,5" means 1234.5. */
function toNumber(value: unknown, decimalComma: boolean): number | undefined {
  if (typeof value === 'number') return Number.isFinite(value) ? value : undefined;
  if (typeof value !== 'string') return undefined;
  let s = value.trim().replace(/\s/g, '');
  if (s === '') return undefined;
  if (decimalComma) s = s.replace(/\./g, '').replace(',', '.');
  const n = Number(s);
  return Number.isFinite(n) ? n : undefined;
}

const str = (value: unknown): string => (value === undefined || value === null ? '' : String(value).trim());

function readRow(raw: Raw, index: number, decimalComma: boolean, problems: string[]): Measurement | null {
  const label = `${index + 1}`;
  const oz = str(raw.oz);
  const unit = str(raw.unit);
  const from = toNumber(raw.station_from, decimalComma);
  const to = toNumber(raw.station_to, decimalComma);
  const cumulative = toNumber(raw.qty_cumulative, decimalComma);
  const periodRaw = raw.qty_period;
  const period = str(periodRaw) === '' ? undefined : toNumber(periodRaw, decimalComma);
  const previousRaw = raw.qty_previous;
  let previous = str(previousRaw) === '' ? undefined : toNumber(previousRaw, decimalComma);
  const finalRaw = raw.qty_final;
  const final = str(finalRaw) === '' ? undefined : toNumber(finalRaw, decimalComma);
  const uncertaintyRaw = raw.uncertainty;
  const uncertainty = str(uncertaintyRaw) === '' ? 0 : toNumber(uncertaintyRaw, decimalComma);
  const side = SIDES[str(raw.side).toLowerCase()];
  const status = STATUSES[str(raw.status).toLowerCase()];

  const missing: string[] = [];
  if (!oz) missing.push('oz');
  if (!unit) missing.push('unit');
  if (from === undefined) missing.push('station_from');
  if (to === undefined) missing.push('station_to');
  if (cumulative === undefined) missing.push('qty_cumulative');
  if (str(periodRaw) !== '' && period === undefined) missing.push('qty_period');
  if (str(previousRaw) !== '' && previous === undefined) missing.push('qty_previous');
  if (str(finalRaw) !== '' && final === undefined) missing.push('qty_final');
  if (uncertainty === undefined) missing.push('uncertainty');
  if (side === undefined) missing.push('side');
  if (status === undefined) missing.push('status');
  if (missing.length) {
    problems.push(`${label}: ${missing.join(', ')}`);
    return null;
  }
  // Without a previous quantity, it follows from the period; without either, nothing was there before.
  if (previous === undefined) previous = period !== undefined ? cumulative! - period : 0;

  return {
    id: str(raw.id) || `row-${index + 1}`,
    oz,
    unit,
    stationFrom: from!,
    stationTo: to!,
    side: side!,
    qtyPrevious: previous,
    qtyCumulative: cumulative!,
    qtyPeriod: period,
    qtyFinal: final,
    uncertainty: uncertainty!,
    method: str(raw.method),
    evidenceRef: str(raw.evidence_ref) || undefined,
    status: status!,
    note: str(raw.note) || undefined,
  };
}

function finish(rows: Raw[], decimalComma: boolean): Measurement[] {
  const problems: string[] = [];
  const measurements = rows
    .map((row, i) => readRow(row, i, decimalComma, problems))
    .filter((m): m is Measurement => m !== null);
  if (problems.length) throw new MeasurementReadError('bad_rows', problems);
  if (!measurements.length) throw new MeasurementReadError('no_rows');
  const seen = new Set<string>();
  const duplicates = measurements.filter((m) => (seen.has(m.id) ? true : (seen.add(m.id), false)));
  if (duplicates.length) throw new MeasurementReadError('duplicate_ids', duplicates.map((m) => m.id));
  return measurements;
}

export function parseMeasurementJson(text: string, fileName: string): MeasurementSet {
  let data: Raw;
  try {
    data = JSON.parse(text) as Raw;
  } catch {
    throw new MeasurementReadError('not_json');
  }
  if (!data || typeof data !== 'object' || !Array.isArray(data.measurements)) {
    throw new MeasurementReadError('no_measurements');
  }
  const project = (data.project ?? {}) as Raw;
  const flights = (data.flights ?? {}) as Raw;
  const quality = (data.quality ?? {}) as Raw;
  return {
    project: { name: str(project.name), number: str(project.number) },
    flights: { previous: str(flights.previous), current: str(flights.current) },
    quality: {
      alignmentOffsetM: toNumber(quality.alignment_offset_m, false),
      alignmentNoiseM: toNumber(quality.alignment_noise_m, false),
      coveragePct: toNumber(quality.coverage_pct, false),
    },
    measurements: finish(data.measurements as Raw[], false),
    source: fileName,
  };
}

/** CSV with a header row, separated by semicolons (decimal commas, as German Excel writes) or commas. */
export function parseCsvRows(text: string): { header: string[]; rows: string[][]; delimiter: string } {
  const clean = text.replace(/^﻿/, '');
  const firstLine = clean.split(/\r?\n/, 1)[0] ?? '';
  const delimiter = (firstLine.match(/;/g)?.length ?? 0) >= (firstLine.match(/,/g)?.length ?? 0) ? ';' : ',';
  const records: string[][] = [];
  let field = '';
  let record: string[] = [];
  let quoted = false;
  for (let i = 0; i < clean.length; i++) {
    const c = clean[i];
    if (quoted) {
      if (c === '"' && clean[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === delimiter) { record.push(field); field = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && clean[i + 1] === '\n') i++;
      record.push(field); field = '';
      if (record.some((f) => f.trim() !== '')) records.push(record);
      record = [];
    } else field += c;
  }
  record.push(field);
  if (record.some((f) => f.trim() !== '')) records.push(record);
  const [header = [], ...rows] = records;
  return { header: header.map((h) => h.trim().toLowerCase()), rows, delimiter };
}

export function parseMeasurementCsv(text: string, fileName: string): MeasurementSet {
  const { header, rows, delimiter } = parseCsvRows(text);
  const required = ['oz', 'unit', 'station_from', 'station_to', 'qty_cumulative'];
  const absent = required.filter((r) => !header.includes(r));
  if (absent.length) throw new MeasurementReadError('missing_columns', absent);
  const raws: Raw[] = rows.map((cells) => Object.fromEntries(header.map((h, i) => [h, cells[i] ?? ''])));
  const firstOf = (column: string) => raws.map((r) => str(r[column])).find(Boolean) ?? '';
  return {
    project: { name: firstOf('project_name'), number: firstOf('project_number') },
    flights: { previous: firstOf('flight_from'), current: firstOf('flight_to') },
    quality: {},
    measurements: finish(raws, delimiter === ';'),
    source: fileName,
  };
}

export function parseMeasurementFile(text: string, fileName: string): MeasurementSet {
  return /\.json$/i.test(fileName) || text.trimStart().startsWith('{')
    ? parseMeasurementJson(text, fileName)
    : parseMeasurementCsv(text, fileName);
}
