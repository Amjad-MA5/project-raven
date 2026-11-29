/**
 * The processing steps from two drone flights to billable quantities, as shown while a takeoff
 * runs.
 *
 * The processing itself (alignment, ground filtering, the detection model, measuring) runs on the
 * team's servers. Until it is connected, `simulateProcessing` plays the steps with fixed durations
 * and the results come from the prepared measurement file. To connect the real service, replace
 * `simulateProcessing` with a function that uploads the flights, reports each step's progress
 * through the same `onProgress` callback and resolves with the service's measurement file.
 */
import { flattenItems } from './gaeb/readBoQ.ts';
import { flightRasters, type Flight } from './flights.ts';
import { normalizeUnit } from './numbers.ts';
import type { ContractBoQ, MeasurementSet, Risk } from './types.ts';

export const STAGES = ['read', 'align', 'ground', 'detect', 'design', 'measure', 'match', 'check'] as const;
export type StageId = (typeof STAGES)[number];

/** How long each step plays in the simulation, in milliseconds. */
export const STAGE_DURATIONS: Record<StageId, number> = {
  read: 3000,
  align: 3500,
  ground: 3500,
  detect: 4500,
  design: 4000,
  measure: 3500,
  match: 2500,
  check: 2500,
};

export interface Progress {
  /** Index of the running step; STAGES.length when all are done. */
  stage: number;
  /** Progress of the running step, 0 to 1. */
  fraction: number;
  /** Progress of the whole run, 0 to 1. */
  overall: number;
  done: boolean;
}

export interface Flights {
  previous: Flight;
  current: Flight;
}

/** Plays the steps; returns a function that stops the run. */
export function simulateProcessing(onProgress: (p: Progress) => void, speed = 1): () => void {
  const durations = STAGES.map((s) => STAGE_DURATIONS[s] / speed);
  const total = durations.reduce((a, b) => a + b, 0);
  const start = performance.now();
  let frame = 0;
  const tick = (now: number) => {
    const elapsed = now - start;
    if (elapsed >= total) {
      onProgress({ stage: STAGES.length, fraction: 1, overall: 1, done: true });
      return;
    }
    let acc = 0;
    let stage = 0;
    while (stage < durations.length - 1 && elapsed >= acc + durations[stage]) acc += durations[stage++];
    onProgress({ stage, fraction: (elapsed - acc) / durations[stage], overall: elapsed / total, done: false });
    frame = requestAnimationFrame(tick);
  };
  frame = requestAnimationFrame(tick);
  return () => cancelAnimationFrame(frame);
}

export const COMPLETE: Progress = { stage: STAGES.length, fraction: 1, overall: 1, done: true };

/** An element the detection step counted or measured, e.g. 40 manholes or 1,487 m of curb. */
export interface DetectedElement {
  oz: string;
  text: string;
  total: number;
  unit: string;
}

/** What each step reports when it finishes: a message key, its values, and for detection the elements. */
export type StageResults = Record<
  StageId,
  { key: string; params: Record<string, string | number>; elements?: DetectedElement[] }
>;

/**
 * The step results, taken from the headers of the flights' GeoTIFFs and from the measurements and
 * risks the bill is built on, so the numbers shown during processing are the ones in the bill.
 */
export function stageResults(
  flights: Flights,
  boq: ContractBoQ,
  set: MeasurementSet,
  risks: Risk[],
): StageResults {
  const items = new Map(flattenItems(boq).map(({ item }) => [item.oz, item]));
  const totals = new Map<string, number>();
  for (const m of set.measurements) totals.set(m.oz, (totals.get(m.oz) ?? 0) + m.qtyCumulative);

  // Counted and linear elements are what the detection model finds; areas and volumes come from surfaces.
  const detected: DetectedElement[] = [];
  let areas = 0;
  let volumes = 0;
  for (const [oz, total] of totals) {
    const item = items.get(oz);
    const unit = normalizeUnit(item?.unit ?? set.measurements.find((m) => m.oz === oz)?.unit ?? '');
    if (unit === 'Stk' || unit === 'm') detected.push({ oz, text: item?.shortText ?? oz, total, unit });
    else if (unit === 'm2') areas++;
    else if (unit === 'm3') volumes++;
  }
  const sections = new Set(set.measurements.map((m) => `${m.stationFrom}-${m.stationTo}`)).size;
  const from = Math.min(...set.measurements.map((m) => m.stationFrom));
  const to = Math.max(...set.measurements.map((m) => m.stationTo));
  const matched = [...totals.keys()].filter((oz) => items.has(oz)).length;
  const q = set.quality ?? {};
  const rasters = [...flightRasters(flights.previous), ...flightRasters(flights.current)];

  return {
    read: {
      key: 'resRead',
      params: {
        files: rasters.length,
        mpx: rasters.reduce((sum, r) => sum + r.width * r.height, 0) / 1e6,
        gb: rasters.reduce((sum, r) => sum + r.sizeBytes, 0) / 1e9,
      },
    },
    align: q.alignmentOffsetM !== undefined
      ? { key: 'resAlign', params: { offset: (q.alignmentOffsetM ?? 0) * 100, noise: (q.alignmentNoiseM ?? 0) * 100 } }
      : { key: 'resAlignPlain', params: {} },
    ground: q.coveragePct !== undefined
      ? { key: 'resGround', params: { pct: q.coveragePct } }
      : { key: 'resGroundPlain', params: {} },
    detect: { key: 'resDetect', params: { n: detected.length }, elements: detected },
    design: { key: 'resDesign', params: { areas, volumes } },
    measure: { key: 'resMeasure', params: { rows: set.measurements.length, sections, from, to } },
    match: { key: 'resMatch', params: { matched, all: totals.size, outside: totals.size - matched } },
    check: {
      key: 'resCheck',
      params: {
        critical: risks.filter((r) => r.severity === 'critical').length,
        warning: risks.filter((r) => r.severity === 'warning').length,
      },
    },
  };
}
