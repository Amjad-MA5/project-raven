/**
 * Real processing in the browser: read every point of the two imported flights, average them on
 * the site bundle's 1 m grid, align them against the earlier flights and measure the bill with the
 * exporter's rules. Ground filtering and the machine detector are not run here.
 */
import { billFromBundle } from '../site/bill.ts';
import type { Flight, PairQuality, SiteBundle } from '../site/bundle.ts';
import { gridCloud } from '../site/cloud.ts';
import { footprint, pairQuality } from '../site/grid.ts';
import type { FlightFile } from './lasHeader.ts';
import { STAGES, type Progress } from './pipeline.ts';
import type { MeasurementSet } from './types.ts';

/** The clouds do not cover the site's design area. */
export class OffSiteError extends Error {}

const READ_SHARE = 0.85;
const pause = (ms: number) => new Promise((r) => setTimeout(r, ms));

export async function processClouds(
  base: SiteBundle,
  flights: { previous: FlightFile; current: FlightFile },
  onProgress: (p: Progress) => void,
  signal?: AbortSignal,
): Promise<{ bundle: SiteBundle; set: MeasurementSet }> {
  const files = [flights.previous, flights.current];
  if (files.some((f) => !f.file)) throw new Error('no_file');
  const foot = footprint(base.design.okd, base.design.ep);

  const grids: Flight[] = [];
  for (const [i, f] of files.entries()) {
    const g = await gridCloud(
      f.file!,
      base.grid,
      (x) => onProgress({ stage: 0, fraction: (i + x) / 2, overall: ((i + x) / 2) * READ_SHARE, done: false }),
      signal,
    );
    let covered = 0;
    for (let k = 0; k < foot.length; k++) if (foot[k] && Number.isFinite(g.dem[k])) covered++;
    if (covered === 0) throw new OffSiteError(f.fileName);
    const id = i === 1 && f.date === flights.previous.date ? `${f.date}-b` : f.date || f.fileName;
    grids.push({ id, date: f.date, dem: g.dem });
  }

  // Earlier flights stay as the baseline; imported ones replace any stored flight from their dates on.
  const earlier = base.flights.filter((f) => f.date < grids[0].date);
  const all = [...earlier, ...grids];
  const step = async (stage: number) => {
    onProgress({ stage, fraction: 0, overall: READ_SHARE + ((1 - READ_SHARE) * stage) / STAGES.length, done: false });
    await pause(120);
  };

  await step(1);
  const quality: PairQuality[] = [];
  for (let a = 0; a < all.length; a++)
    for (let b = a + 1; b < all.length; b++) quality.push({ from: all[a].id, to: all[b].id, ...pairQuality(all[a].dem, all[b].dem, foot) });

  for (let s = 2; s < STAGES.length; s++) await step(s);
  const bundle: SiteBundle = { ...base, flights: all, quality, measurements: undefined };
  const set = billFromBundle(bundle);
  return { bundle: { ...bundle, measurements: set }, set };
}
