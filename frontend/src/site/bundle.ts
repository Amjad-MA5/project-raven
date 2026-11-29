/**
 * Site bundle: the backend's map data for the Site view (written by abhay_core/analysis/export_site_bundle.py
 * and site_pipeline.py). One shared grid, rasters as float32 (NaN = no data)
 * or int16 centimetres, row 0 = north, everything in EPSG:25832 metres.
 */
import { parseMeasurementJson } from '../lib/measurements.ts';
import type { MeasurementSet } from '../lib/types.ts';

export type Ring = [number, number][];
/** x, y, station (m). */
export type AxisPoint = [number, number, number];
export type Bounds = [number, number, number, number];

export interface SiteObject { cls: string; x: number; y: number; score: number; flight: string }
/** x0 / y0 = top-left corner of the top-left cell. */
export interface GridSpec { cellM: number; x0: number; y0: number; width: number; height: number }
export interface ImageRef { url: string; bounds: Bounds }
export interface Flight {
  id: string;
  date: string;
  dem: Float32Array;
  mask?: Uint8Array;
  image?: { overview: ImageRef; tiles: ImageRef[] };
}
export interface PairQuality { from: string; to: string; biasM: number; nmadM: number; coveragePct: number }
export interface SiteBundle {
  project: { name: string; number: string };
  grid: GridSpec;
  design: { okd: Float32Array; ep: Float32Array; outlineOkd: Ring[]; outlineEp: Ring[]; axis: AxisPoint[] };
  flights: Flight[];
  quality: PairQuality[];
  objects: SiteObject[];
  measurements?: MeasurementSet;
}

export type SiteBundleErrorCode = 'no_site_json' | 'bad_version' | 'missing_file' | 'size_mismatch';
export class SiteBundleError extends Error {
  constructor(readonly code: SiteBundleErrorCode, readonly file = '') {
    super(file ? `${code}: ${file}` : code);
  }
}

const NODATA = -32768;

export function decodeI16(buf: ArrayBuffer, baseZ: number): Float32Array {
  const raw = new Int16Array(buf);
  const out = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i++) out[i] = raw[i] === NODATA ? NaN : raw[i] / 100 + baseZ;
  return out;
}

/** Where the bundle's files come from: a served folder or files the user picked. */
interface Source {
  text(name: string): Promise<string>;
  bytes(name: string): Promise<ArrayBuffer>;
  url(name: string): string;
}

/* eslint-disable @typescript-eslint/no-explicit-any -- site.json is validated field by field below */
async function load(src: Source): Promise<SiteBundle> {
  const j: any = JSON.parse(await src.text('site.json'));
  const enc = j.grid?.encoding;
  if (j.version !== 1 || (enc !== 'float32' && enc !== 'int16-cm')) throw new SiteBundleError('bad_version');
  const g = j.grid;
  const grid: GridSpec = { cellM: g.cell_m, x0: g.x0, y0: g.y0, width: g.width, height: g.height };
  const cells = grid.width * grid.height;
  const raster = async (name: string, bytesPerCell: number) => {
    const buf = await src.bytes(name);
    if (buf.byteLength !== cells * bytesPerCell) throw new SiteBundleError('size_mismatch', name);
    return buf;
  };
  const height = async (name: string) =>
    enc === 'float32' ? new Float32Array(await raster(name, 4)) : decodeI16(await raster(name, 2), g.base_z);
  const image = (ref: any) => ref && { url: src.url(ref.href), bounds: ref.bounds as Bounds };

  const [okd, ep] = await Promise.all([height(j.design.okd), height(j.design.ep)]);
  const flights: Flight[] = await Promise.all(
    (j.flights as any[]).map(async (f) => ({
      id: f.id,
      date: f.date,
      dem: await height(f.dem),
      mask: f.mask ? new Uint8Array(await raster(f.mask, 1)) : undefined,
      image: f.image && { overview: image(f.image.overview), tiles: (f.image.tiles ?? []).map(image) },
    })),
  );
  const measurements = j.measurements ? parseMeasurementJson(await src.text(j.measurements), j.measurements) : undefined;
  return {
    project: j.project,
    grid,
    design: { okd, ep, outlineOkd: j.design.outline_okd ?? [], outlineEp: j.design.outline_ep ?? [], axis: j.design.axis ?? [] },
    flights,
    quality: (j.quality ?? []).map((q: any) => ({ from: q.from, to: q.to, biasM: q.bias_m, nmadM: q.nmad_m, coveragePct: q.coverage_pct })),
    objects: (j.objects ?? []).map((o: any) => ({ cls: o.class ?? o.cls, x: o.x, y: o.y, score: o.score, flight: o.flight })),
    measurements,
  };
}
/* eslint-enable @typescript-eslint/no-explicit-any */

/** A bundle served under baseUrl (e.g. `${import.meta.env.BASE_URL}local-site/`). Rejects with no_site_json on 404. */
export function loadBundleFromUrl(baseUrl: string): Promise<SiteBundle> {
  const get = async (name: string) => {
    const r = await fetch(baseUrl + name);
    if (!r.ok) throw new SiteBundleError(name === 'site.json' ? 'no_site_json' : 'missing_file', name);
    return r;
  };
  return load({
    text: async (n) => (await get(n)).text(),
    bytes: async (n) => (await get(n)).arrayBuffer(),
    url: (n) => baseUrl + n,
  });
}

/** A bundle folder the user picked (`<input webkitdirectory>`); files are matched by name. */
export function loadBundleFromFiles(files: ArrayLike<File>): Promise<SiteBundle> {
  const byName = new Map(Array.from(files, (f) => [f.name, f] as const));
  const get = (name: string) => {
    const f = byName.get(name);
    if (!f) throw new SiteBundleError(name === 'site.json' ? 'no_site_json' : 'missing_file', name);
    return f;
  };
  return Promise.resolve().then(() =>
    load({ text: (n) => get(n).text(), bytes: (n) => get(n).arrayBuffer(), url: (n) => URL.createObjectURL(get(n)) }),
  );
}
