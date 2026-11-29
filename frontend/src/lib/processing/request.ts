/** The job Raven sends to the processing service: the flights by fingerprint, and the contract items to measure. */
import type { Flight } from '../flights.ts';
import { flattenItems } from '../gaeb/readBoQ.ts';
import type { RasterFile } from '../geotiff.ts';
import { atvForItem } from '../norms.ts';
import type { ContractBoQ } from '../types.ts';
import type { JobRequest, RasterRef } from './api.ts';

const ref = (r: RasterFile | undefined): RasterRef | undefined =>
  r?.fingerprint ? { fingerprint: r.fingerprint, file_name: r.fileName, size_bytes: r.sizeBytes } : undefined;

const flight = (f: Flight) => ({
  date: f.date,
  ...(f.elevation && { elevation: ref(f.elevation) }),
  ...(f.orthophoto && { orthophoto: ref(f.orthophoto) }),
});

/**
 * Each item goes with its trade standard (ATV), so the service measures it by that standard's
 * section 5 and says which one it used.
 */
export function jobRequest(flights: { previous: Flight; current: Flight }, contract: ContractBoQ): JobRequest {
  return {
    flights: { previous: flight(flights.previous), current: flight(flights.current) },
    contract: {
      project: { name: contract.projectName, number: contract.projectNumber },
      items: flattenItems(contract).map(({ item, categories }) => ({
        oz: item.oz,
        short_text: item.shortText,
        unit: item.unit,
        qty: item.qty,
        atv: `DIN ${atvForItem(item, categories)}`,
      })),
    },
  };
}
