/**
 * Reads the public header of a LAS or LAZ point cloud: point count, bounds, version, software and
 * coordinate system. LAZ keeps this header uncompressed, so the first 64 KB of a file are enough,
 * whatever its size; the points themselves are never read here.
 */

export interface FlightFile {
  fileName: string;
  sizeBytes: number;
  version: string;
  pointFormat: number;
  compressed: boolean;
  pointCount: number;
  /** minX, minY, minZ, maxX, maxY, maxZ in file units (metres for UTM). */
  bounds: [number, number, number, number, number, number];
  software: string;
  /** Name of the coordinate system from the file's WKT, or '' when the file does not name it. */
  crsName: string;
  /** Flight date, YYYY-MM-DD: from the file name, else the header's creation date, else ''. */
  date: string;
  /** The file itself, kept so the points can be read in the browser; absent for the example flights. */
  file?: Blob;
}

export class LasHeaderError extends Error {}

/** How much of the file the header (with its coordinate system record) needs. */
export const HEADER_BYTES = 65536;

const text = (view: DataView, offset: number, length: number) => {
  let s = '';
  for (let i = 0; i < length; i++) {
    const c = view.getUint8(offset + i);
    if (c === 0) break;
    s += String.fromCharCode(c);
  }
  return s.trim();
};

function dateFrom(fileName: string, year: number, dayOfYear: number): string {
  const named = /(20\d{2})[-_]?(\d{2})[-_]?(\d{2})/.exec(fileName);
  if (named && +named[2] >= 1 && +named[2] <= 12 && +named[3] >= 1 && +named[3] <= 31) {
    return `${named[1]}-${named[2]}-${named[3]}`;
  }
  if (year > 1990 && dayOfYear >= 1 && dayOfYear <= 366) {
    return new Date(Date.UTC(year, 0, dayOfYear)).toISOString().slice(0, 10);
  }
  return '';
}

export function parseLasHeader(buffer: ArrayBuffer, fileName: string, sizeBytes: number): FlightFile {
  if (buffer.byteLength < 227) throw new LasHeaderError('too_short');
  const view = new DataView(buffer);
  if (text(view, 0, 4) !== 'LASF') throw new LasHeaderError('not_las');
  const major = view.getUint8(24);
  const minor = view.getUint8(25);
  const software = text(view, 58, 32) || text(view, 26, 32);
  const dayOfYear = view.getUint16(90, true);
  const year = view.getUint16(92, true);
  const headerSize = view.getUint16(94, true);
  const vlrCount = view.getUint32(100, true);
  const formatByte = view.getUint8(104);
  let pointCount = view.getUint32(107, true);
  if (minor >= 4 && buffer.byteLength >= 255) {
    const big = Number(view.getBigUint64(247, true));
    if (big > 0) pointCount = big;
  }
  const d = (o: number) => view.getFloat64(o, true);
  const bounds: FlightFile['bounds'] = [d(187), d(203), d(219), d(179), d(195), d(211)];

  // Coordinate system: the WKT record (LASF_Projection, id 2112) among the variable-length records.
  let crsName = '';
  let pos = headerSize;
  for (let i = 0; i < vlrCount && pos + 54 <= buffer.byteLength; i++) {
    const user = text(view, pos + 2, 16);
    const id = view.getUint16(pos + 18, true);
    const length = view.getUint16(pos + 20, true);
    if (user === 'LASF_Projection' && id === 2112 && pos + 54 + length <= buffer.byteLength) {
      const wkt = text(view, pos + 54, length);
      const name = /^(?:PROJCS|PROJCRS|GEOGCS|COMPD_CS)\["([^"]+)"/.exec(wkt)?.[1] ?? '';
      crsName = name.toLowerCase() === 'unknown' ? '' : name;
      break;
    }
    pos += 54 + length;
  }

  return {
    fileName,
    sizeBytes,
    version: `${major}.${minor}`,
    pointFormat: formatByte & 0x3f,
    compressed: (formatByte & 0x80) !== 0 || /\.laz$/i.test(fileName),
    pointCount,
    bounds,
    software,
    crsName,
    date: dateFrom(fileName, year, dayOfYear),
  };
}

export async function readFlightFile(file: File): Promise<FlightFile> {
  const head = await file.slice(0, HEADER_BYTES).arrayBuffer();
  return { ...parseLasHeader(head, file.name, file.size), file };
}

/** Plan area of the bounding box, in square kilometres. */
export const areaKm2 = (f: FlightFile) => ((f.bounds[3] - f.bounds[0]) * (f.bounds[4] - f.bounds[1])) / 1e6;

/**
 * The two K158 flights of the hackathon data set, as their headers state them, for demonstrations
 * without the 1 GB files at hand.
 */
export const EXAMPLE_FLIGHTS: { previous: FlightFile; current: FlightFile } = {
  previous: {
    fileName: 'K158_2026-01-15.laz',
    sizeBytes: 1_101_998_383,
    version: '1.4',
    pointFormat: 7,
    compressed: true,
    pointCount: 143_130_027,
    bounds: [389732.23, 5881781.81, -16.2, 391731.47, 5884465.34, 41.71],
    software: 'Propeller',
    crsName: '',
    date: '2026-01-15',
  },
  current: {
    fileName: 'K158_2026-11-05.laz',
    sizeBytes: 965_143_013,
    version: '1.4',
    pointFormat: 7,
    compressed: true,
    pointCount: 108_174_739,
    bounds: [389098.37, 5881754.33, -12.86, 391739.64, 5884563.54, 74.87],
    software: 'Propeller',
    crsName: 'ETRS89 / UTM zone 32N',
    date: '2026-11-05',
  },
};
