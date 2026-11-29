/**
 * Reads the header of a GeoTIFF from a drone flight: an elevation model (Höhenmodell, one height
 * per pixel) or an orthophoto. Only the first image directory and the tags it points to are read,
 * wherever they sit in the file, so files of many gigabytes open at once; the pixels are never
 * read here. Classic TIFF and BigTIFF, in either byte order.
 */

import { fingerprint } from './processing/fingerprint.ts';

/** An elevation model holds one height per pixel; an orthophoto holds colour. */
export type RasterKind = 'elevation' | 'orthophoto';

export interface RasterFile {
  fileName: string;
  sizeBytes: number;
  kind: RasterKind;
  bigTiff: boolean;
  width: number;
  height: number;
  /** Samples per pixel, alpha included. */
  bands: number;
  /** Bits per sample of the first band. */
  bits: number;
  sampleFormat: 'uint' | 'int' | 'float';
  /** E.g. 'LZW', 'Deflate', 'JPEG'; 'none' when uncompressed. */
  compression: string;
  /** Whether the file places its pixels on the ground (GeoTIFF tags). */
  georeferenced: boolean;
  /** Ground size of one pixel, in metres; 0 when the file does not tell. */
  pixelSizeM: number;
  /** Ground area the image covers, in square kilometres; 0 when the file does not tell. */
  areaKm2: number;
  software: string;
  /** Name of the coordinate system, or '' when the file does not name it. */
  crsName: string;
  /** EPSG code of the coordinate system; 0 when unknown or user-defined. */
  epsg: number;
  /** Flight date, YYYY-MM-DD: from the file name (2026-11-05, 20261105 or 261105), else the file's DateTime tag, else ''. */
  date: string;
  /** Identity shared with the processing service (lib/processing/fingerprint.ts); absent for example data. */
  fingerprint?: string;
  /** Where the processing service keeps the file, for files chosen from its list. */
  location?: string;
}

export class TiffReadError extends Error {}

/** Reads `length` bytes at `offset`; fewer at the end of the file. */
export type ByteSource = (offset: number, length: number) => Promise<ArrayBuffer>;

/** Most GeoTIFFs keep their tags near the start; reads inside this range share one read. */
const HEAD_BYTES = 65536;
/** Tag values larger than this (tile offsets, say) are never needed and not read. */
const MAX_VALUE_BYTES = 1 << 20;

export const bufferSource = (buffer: ArrayBuffer): ByteSource => async (offset, length) =>
  buffer.slice(offset, offset + length);

export function fileSource(file: Blob): ByteSource {
  let head: Promise<ArrayBuffer> | undefined;
  return async (offset, length) => {
    if (offset + length <= HEAD_BYTES) {
      head ??= file.slice(0, HEAD_BYTES).arrayBuffer();
      return (await head).slice(offset, offset + length);
    }
    return file.slice(offset, offset + length).arrayBuffer();
  };
}

const TAG = {
  width: 256,
  height: 257,
  bits: 258,
  compression: 259,
  photometric: 262,
  samples: 277,
  software: 305,
  dateTime: 306,
  extraSamples: 338,
  sampleFormat: 339,
  pixelScale: 33550,
  tiepoint: 33922,
  transformation: 34264,
  geoKeys: 34735,
  geoDoubles: 34736,
  geoAscii: 34737,
} as const;
const WANTED = new Set<number>(Object.values(TAG));

/** Bytes per value of each TIFF field type. */
const TYPE_SIZE: Record<number, number> = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8 };

const COMPRESSION: Record<number, string> = {
  1: 'none', 2: 'CCITT', 5: 'LZW', 6: 'JPEG', 7: 'JPEG', 8: 'Deflate', 32773: 'PackBits', 32946: 'Deflate',
  34712: 'JPEG 2000', 34887: 'LERC', 34925: 'LZMA', 50000: 'ZSTD', 50001: 'WebP', 50002: 'JPEG XL',
};

const GEO_KEY = {
  modelType: 1024,
  citation: 1026,
  geographicType: 2048,
  geogCitation: 2049,
  projectedType: 3072,
  pcsCitation: 3073,
  linearUnits: 3076,
} as const;
const USER_DEFINED = 32767;

/** Names of the coordinate systems drone surveys in Germany use; others are shown by their code. */
function epsgName(code: number): string {
  if (code >= 25828 && code <= 25838) return `ETRS89 / UTM zone ${code - 25800}N`;
  if (code >= 32601 && code <= 32660) return `WGS 84 / UTM zone ${code - 32600}N`;
  if (code >= 31466 && code <= 31469) return `DHDN / 3-degree Gauss-Kruger zone ${code - 31464}`;
  const named: Record<number, string> = {
    4647: 'ETRS89 / UTM zone 32N (zE-N)',
    5650: 'ETRS89 / UTM zone 33N (zE-N)',
    3857: 'WGS 84 / Pseudo-Mercator',
    4326: 'WGS 84',
    4258: 'ETRS89',
  };
  return named[code] ?? '';
}

/** A coordinate-system name from a citation key; ESRI software writes "PCS Name = …". */
function citationName(citation: string | undefined): string {
  const name = (/PCS Name = ([^|]+)/.exec(citation ?? '')?.[1] ?? citation ?? '').trim();
  return /^(unknown|unnamed|user[- ]defined)/i.test(name) ? '' : name;
}

function dateFrom(fileName: string, dateTime: string): string {
  const named = /(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})/.exec(fileName);
  if (named && +named[2] >= 1 && +named[2] <= 12 && +named[3] >= 1 && +named[3] <= 31) {
    return `${named[1]}-${named[2]}-${named[3]}`;
  }
  // Survey exports such as "…_VerlegungK158_261105_Bestand_…" write YYMMDD.
  const short = /(?<!\d)(2\d)(\d{2})(\d{2})(?!\d)/.exec(fileName);
  if (short && +short[2] >= 1 && +short[2] <= 12 && +short[3] >= 1 && +short[3] <= 31) {
    return `20${short[1]}-${short[2]}-${short[3]}`;
  }
  const tag = /^(\d{4}):(\d{2}):(\d{2})/.exec(dateTime);
  if (tag && +tag[1] > 1990 && +tag[2] >= 1 && +tag[2] <= 12 && +tag[3] >= 1 && +tag[3] <= 31) {
    return `${tag[1]}-${tag[2]}-${tag[3]}`;
  }
  return '';
}

export async function parseTiff(read: ByteSource, fileName: string, sizeBytes: number): Promise<RasterFile> {
  const head = new DataView(await read(0, 16));
  if (head.byteLength < 8) throw new TiffReadError('too_short');
  const order = head.getUint16(0, false);
  if (order !== 0x4949 && order !== 0x4d4d) throw new TiffReadError('not_tiff');
  const le = order === 0x4949;
  const version = head.getUint16(2, le);
  if (version !== 42 && version !== 43) throw new TiffReadError('not_tiff');
  const big = version === 43;
  if (big && head.byteLength < 16) throw new TiffReadError('too_short');
  const ifd = big ? Number(head.getBigUint64(8, le)) : head.getUint32(4, le);
  if (ifd < 8 || ifd >= sizeBytes) throw new TiffReadError('bad_ifd');

  // The first image directory: the full-resolution image (overviews and masks follow it).
  const countBytes = big ? 8 : 2;
  const countView = new DataView(await read(ifd, countBytes));
  if (countView.byteLength < countBytes) throw new TiffReadError('bad_ifd');
  const count = big ? Number(countView.getBigUint64(0, le)) : countView.getUint16(0, le);
  const entrySize = big ? 20 : 12;
  if (count === 0 || count > 4096) throw new TiffReadError('bad_ifd');
  const entries = new DataView(await read(ifd + countBytes, count * entrySize));
  if (entries.byteLength < count * entrySize) throw new TiffReadError('bad_ifd');

  const inlineBytes = big ? 8 : 4;
  const tags = new Map<number, { type: number; count: number; at: number }>();
  for (let i = 0; i < count; i++) {
    const at = i * entrySize;
    const id = entries.getUint16(at, le);
    if (!WANTED.has(id)) continue;
    tags.set(id, {
      type: entries.getUint16(at + 2, le),
      count: big ? Number(entries.getBigUint64(at + 4, le)) : entries.getUint32(at + 4, le),
      at: at + (big ? 12 : 8),
    });
  }

  const raw = async (id: number): Promise<{ view: DataView; type: number; count: number } | undefined> => {
    const tag = tags.get(id);
    const size = tag && TYPE_SIZE[tag.type];
    if (!tag || !size) return undefined;
    const bytes = size * tag.count;
    if (bytes <= inlineBytes) return { view: new DataView(entries.buffer, entries.byteOffset + tag.at, bytes), ...tag };
    if (bytes > MAX_VALUE_BYTES) return undefined;
    const offset = big ? Number(entries.getBigUint64(tag.at, le)) : entries.getUint32(tag.at, le);
    const view = new DataView(await read(offset, bytes));
    return view.byteLength === bytes ? { view, ...tag } : undefined;
  };
  const value: Record<number, (v: DataView, o: number) => number> = {
    1: (v, o) => v.getUint8(o),
    6: (v, o) => v.getInt8(o),
    7: (v, o) => v.getUint8(o),
    3: (v, o) => v.getUint16(o, le),
    8: (v, o) => v.getInt16(o, le),
    4: (v, o) => v.getUint32(o, le),
    13: (v, o) => v.getUint32(o, le),
    9: (v, o) => v.getInt32(o, le),
    11: (v, o) => v.getFloat32(o, le),
    12: (v, o) => v.getFloat64(o, le),
    16: (v, o) => Number(v.getBigUint64(o, le)),
    18: (v, o) => Number(v.getBigUint64(o, le)),
    17: (v, o) => Number(v.getBigInt64(o, le)),
    5: (v, o) => v.getUint32(o, le) / (v.getUint32(o + 4, le) || 1),
    10: (v, o) => v.getInt32(o, le) / (v.getInt32(o + 4, le) || 1),
  };
  const numbers = async (id: number): Promise<number[]> => {
    const r = await raw(id);
    const get = r && value[r.type];
    if (!r || !get) return [];
    const size = TYPE_SIZE[r.type];
    return Array.from({ length: r.count }, (_, i) => get(r.view, i * size));
  };
  const text = async (id: number): Promise<string> => {
    const r = await raw(id);
    if (!r || r.type !== 2) return '';
    return new TextDecoder().decode(new Uint8Array(r.view.buffer, r.view.byteOffset, r.view.byteLength));
  };
  const first = async (id: number, fallback: number) => (await numbers(id))[0] ?? fallback;

  const width = await first(TAG.width, 0);
  const height = await first(TAG.height, 0);
  if (!width || !height) throw new TiffReadError('bad_ifd');
  const bands = await first(TAG.samples, 1);
  const bits = await first(TAG.bits, 1);
  const photometric = await first(TAG.photometric, -1);
  const extra = (await numbers(TAG.extraSamples)).length;
  const sampleFormat = ({ 2: 'int', 3: 'float' } as const)[await first(TAG.sampleFormat, 1)] ?? 'uint';
  const compressionCode = await first(TAG.compression, 1);

  // Colour (RGB, YCbCr, palette) or three bands make an orthophoto. One band of floats, signed
  // or 16-bit and wider values is a height per pixel; one band of 8 bits is a greyscale photo.
  const colour = photometric === 2 || photometric === 3 || photometric === 6 || bands - extra >= 3;
  const kind: RasterKind = !colour && (sampleFormat !== 'uint' || bits >= 16) ? 'elevation' : 'orthophoto';

  // Georeference: pixel size and the corner, or a full transformation matrix.
  const scale = await numbers(TAG.pixelScale);
  const tie = await numbers(TAG.tiepoint);
  const matrix = await numbers(TAG.transformation);
  let step: [number, number] | null = null;
  let centre: [number, number] = [0, 0];
  if (scale.length >= 2 && tie.length >= 6) {
    step = [scale[0], scale[1]];
    const x0 = tie[3] - tie[0] * scale[0];
    const y0 = tie[4] + tie[1] * scale[1];
    centre = [x0 + (width * scale[0]) / 2, y0 - (height * scale[1]) / 2];
  } else if (matrix.length >= 16) {
    step = [Math.hypot(matrix[0], matrix[4]), Math.hypot(matrix[1], matrix[5])];
    centre = [
      matrix[0] * (width / 2) + matrix[1] * (height / 2) + matrix[3],
      matrix[4] * (width / 2) + matrix[5] * (height / 2) + matrix[7],
    ];
  }
  const georeferenced = step !== null && step[0] > 0 && step[1] > 0;

  // Coordinate system, from the GeoKey directory.
  const dir = await numbers(TAG.geoKeys);
  const doubles = await numbers(TAG.geoDoubles);
  const ascii = await text(TAG.geoAscii);
  const keys = new Map<number, number | string>();
  for (let k = 0; dir.length >= 4 && k < dir[3] && 4 + k * 4 + 3 < dir.length; k++) {
    const [id, location, n, offset] = dir.slice(4 + k * 4, 8 + k * 4);
    if (location === 0) keys.set(id, offset);
    else if (location === TAG.geoAscii) keys.set(id, ascii.slice(offset, offset + n).replace(/[|\0]+$/, ''));
    else if (location === TAG.geoDoubles && n >= 1) keys.set(id, doubles[offset]);
  }
  const key = (id: number) => {
    const v = keys.get(id);
    return typeof v === 'number' ? v : undefined;
  };
  const geographic = key(GEO_KEY.modelType) === 2;
  const code = (geographic ? key(GEO_KEY.geographicType) : key(GEO_KEY.projectedType)) ?? 0;
  const epsg = code > 0 && code !== USER_DEFINED ? code : 0;
  const citation = [GEO_KEY.pcsCitation, GEO_KEY.citation, GEO_KEY.geogCitation]
    .map((id) => keys.get(id))
    .find((v): v is string => typeof v === 'string' && citationName(v) !== '');
  const crsName = epsgName(epsg) || citationName(citation) || (epsg ? `EPSG:${epsg}` : '');

  // Ground size of a pixel in metres: degrees for geographic systems, the scale of Web Mercator,
  // and feet where the system says so.
  let pixel: [number, number] = [0, 0];
  if (georeferenced && step) {
    if (geographic) {
      pixel = [step[0] * 111_320 * Math.cos((centre[1] * Math.PI) / 180), step[1] * 110_574];
    } else {
      const unit = ({ 9002: 0.3048, 9003: 1200 / 3937 } as Record<number, number>)[key(GEO_KEY.linearUnits) ?? 9001] ?? 1;
      const mercator = epsg === 3857 ? Math.cos(Math.atan(Math.sinh(centre[1] / 6_378_137))) : 1;
      pixel = [step[0] * unit * mercator, step[1] * unit * mercator];
    }
  }

  return {
    fileName,
    sizeBytes,
    kind,
    bigTiff: big,
    width,
    height,
    bands,
    bits,
    sampleFormat,
    compression: COMPRESSION[compressionCode] ?? String(compressionCode),
    georeferenced,
    pixelSizeM: (pixel[0] + pixel[1]) / 2,
    areaKm2: (width * pixel[0] * height * pixel[1]) / 1e6,
    software: (await text(TAG.software)).replace(/\0.*$/s, '').trim(),
    crsName,
    epsg,
    date: dateFrom(fileName, (await text(TAG.dateTime)).trim()),
  };
}

/** The header facts and the fingerprint that matches the file to its copy on the processing service. */
export async function readRasterFile(file: File): Promise<RasterFile> {
  const [raster, id] = await Promise.all([parseTiff(fileSource(file), file.name, file.size), fingerprint(file)]);
  return { ...raster, fingerprint: id };
}
