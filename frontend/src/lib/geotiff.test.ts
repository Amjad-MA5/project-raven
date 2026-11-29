import { describe, expect, it } from 'vitest';
import { bufferSource, fileSource, parseTiff, TiffReadError } from './geotiff.ts';

type Field = { id: number; type: 2 | 3 | 4 | 12; values: number[] | string };
const SIZE = { 2: 1, 3: 2, 4: 4, 12: 8 };

/** A TIFF with only its tags, as GDAL and drone software write them; `ifdAt` moves the tags further into the file. */
function tiff({ fields, big = false, le = true, ifdAt }: { fields: Field[]; big?: boolean; le?: boolean; ifdAt?: number }) {
  const values = fields.map((f) => (typeof f.values === 'string' ? [...new TextEncoder().encode(`${f.values}\0`)] : f.values));
  const ifd = ifdAt ?? (big ? 16 : 8);
  const entry = big ? 20 : 12;
  const inline = big ? 8 : 4;
  let end = ifd + (big ? 8 : 2) + fields.length * entry + (big ? 8 : 4);
  const outside = values.map((v, i) => {
    const bytes = v.length * SIZE[fields[i].type];
    if (bytes <= inline) return -1;
    const at = end;
    end += bytes + (bytes % 2);
    return at;
  });
  const view = new DataView(new ArrayBuffer(end));
  const offset = (at: number, n: number) => (big ? view.setBigUint64(at, BigInt(n), le) : view.setUint32(at, n, le));
  view.setUint16(0, le ? 0x4949 : 0x4d4d, false);
  view.setUint16(2, big ? 43 : 42, le);
  if (big) view.setUint16(4, 8, le);
  offset(big ? 8 : 4, ifd);
  if (big) view.setBigUint64(ifd, BigInt(fields.length), le);
  else view.setUint16(ifd, fields.length, le);
  fields.forEach((f, i) => {
    const at = ifd + (big ? 8 : 2) + i * entry;
    view.setUint16(at, f.id, le);
    view.setUint16(at + 2, f.type, le);
    offset(at + 4, values[i].length);
    let start = at + (big ? 12 : 8);
    if (outside[i] >= 0) {
      offset(start, outside[i]);
      start = outside[i];
    }
    values[i].forEach((v, k) => {
      const o = start + k * SIZE[f.type];
      if (f.type === 2) view.setUint8(o, v);
      else if (f.type === 3) view.setUint16(o, v, le);
      else if (f.type === 4) view.setUint32(o, v, le);
      else view.setFloat64(o, v, le);
    });
  });
  return view.buffer;
}

const geoKeys = (...keys: [number, number, number, number][]): Field => ({
  id: 34735, type: 3, values: [1, 1, 0, keys.length, ...keys.flat()],
});
const image = (w: number, h: number, more: Field[]): Field[] => [
  { id: 256, type: 4, values: [w] },
  { id: 257, type: 4, values: [h] },
  ...more,
];
const place = (scale: [number, number], x: number, y: number): Field[] => [
  { id: 33550, type: 12, values: [...scale, 0] },
  { id: 33922, type: 12, values: [0, 0, 0, x, y, 0] },
];

describe('GeoTIFF header', () => {
  it('reads an elevation model: size, pixel size, area, compression and coordinate system', async () => {
    const buf = tiff({
      fields: image(9997, 13418, [
        { id: 258, type: 3, values: [32] },
        { id: 259, type: 3, values: [8] },
        { id: 262, type: 3, values: [1] },
        { id: 277, type: 3, values: [1] },
        { id: 339, type: 3, values: [3] },
        ...place([0.2, 0.2], 389732.2, 5884465.3),
        geoKeys([1024, 0, 1, 1], [1025, 0, 1, 1], [1026, 34737, 22, 0], [3072, 0, 1, 25832]),
        { id: 34737, type: 2, values: 'ETRS89 / UTM zone 32N|' },
      ]),
    });
    const r = await parseTiff(bufferSource(buf), 'K158_2026-01-15_DOM.tif', 298_000_000);
    expect(r).toMatchObject({
      kind: 'elevation', bigTiff: false, width: 9997, height: 13418, bands: 1, bits: 32, sampleFormat: 'float',
      compression: 'Deflate', georeferenced: true, crsName: 'ETRS89 / UTM zone 32N', epsg: 25832, date: '2026-01-15',
    });
    expect(r.pixelSizeM).toBeCloseTo(0.2, 6);
    expect(r.areaKm2).toBeCloseTo(5.366, 3);
  });

  it('reads a big-endian BigTIFF orthophoto whose tags sit past the first 64 KB', async () => {
    const buf = tiff({
      big: true,
      le: false,
      ifdAt: 70_000,
      fields: image(110_984, 113_547, [
        { id: 258, type: 3, values: [8, 8, 8, 8] },
        { id: 259, type: 3, values: [50001] },
        { id: 262, type: 3, values: [2] },
        { id: 277, type: 3, values: [4] },
        { id: 305, type: 2, values: 'Example Photogrammetry 2.1' },
        { id: 306, type: 2, values: '2026:11:06 08:12:00' },
        { id: 338, type: 3, values: [2] },
        { id: 339, type: 3, values: [1, 1, 1, 1] },
        ...place([0.025, 0.025], 389000, 5884600),
        geoKeys([1024, 0, 1, 1], [3072, 0, 1, 25832]),
      ]),
    });
    const r = await parseTiff(fileSource(new Blob([buf])), 'ortho.tif', 8_200_000_000);
    expect(r).toMatchObject({
      kind: 'orthophoto', bigTiff: true, bands: 4, bits: 8, compression: 'WebP',
      software: 'Example Photogrammetry 2.1', crsName: 'ETRS89 / UTM zone 32N', date: '2026-11-06',
    });
    expect(r.pixelSizeM).toBeCloseTo(0.025, 6);
    expect(r.areaKm2).toBeCloseTo(7.876, 3);
  });

  it('tells elevation models from photos by their samples', async () => {
    const kind = async (bits: number, format: number, photometric = 1, bands = 1) =>
      (await parseTiff(bufferSource(tiff({ fields: image(10, 10, [
        { id: 258, type: 3, values: Array(bands).fill(bits) },
        { id: 262, type: 3, values: [photometric] },
        { id: 277, type: 3, values: [bands] },
        { id: 339, type: 3, values: Array(bands).fill(format) },
      ]) })), 'a.tif', 1000)).kind;
    expect(await kind(32, 3)).toBe('elevation');
    expect(await kind(16, 2)).toBe('elevation');
    expect(await kind(16, 1)).toBe('elevation');
    expect(await kind(8, 1)).toBe('orthophoto');
    expect(await kind(8, 1, 2, 3)).toBe('orthophoto');
  });

  it('reports a plain TIFF as not georeferenced', async () => {
    const r = await parseTiff(bufferSource(tiff({ fields: image(400, 300, [{ id: 259, type: 3, values: [1] }]) })), 'scan.tif', 120_000);
    expect(r).toMatchObject({ georeferenced: false, crsName: '', epsg: 0, pixelSizeM: 0, areaKm2: 0, compression: 'none', date: '' });
  });

  it('measures pixels of a geographic coordinate system in metres', async () => {
    const r = await parseTiff(bufferSource(tiff({
      fields: image(10_000, 10_000, [...place([3e-7, 2e-7], 7.5, 52.001), geoKeys([1024, 0, 1, 2], [2048, 0, 1, 4326])]),
    })), 'a.tif', 1000);
    expect(r.crsName).toBe('WGS 84');
    expect(r.pixelSizeM).toBeCloseTo(0.0213, 3);
  });

  it('names user-defined systems from their citation, and leaves unknown ones unnamed', async () => {
    const citation = 'PCS Name = ETRS_1989_UTM_Zone_32N|GCS Name = GCS_ETRS_1989|';
    const named = await parseTiff(bufferSource(tiff({
      fields: image(10, 10, [
        ...place([1, 1], 0, 10),
        geoKeys([1024, 0, 1, 1], [3072, 0, 1, 32767], [3073, 34737, citation.length, 0]),
        { id: 34737, type: 2, values: citation },
      ]),
    })), 'a.tif', 1000);
    expect(named).toMatchObject({ crsName: 'ETRS_1989_UTM_Zone_32N', epsg: 0 });

    const unknown = await parseTiff(bufferSource(tiff({
      fields: image(10, 10, [
        ...place([1, 1], 0, 10),
        geoKeys([1024, 0, 1, 1], [1026, 34737, 8, 0], [3072, 0, 1, 32767]),
        { id: 34737, type: 2, values: 'unknown|' },
      ]),
    })), 'a.tif', 1000);
    expect(unknown).toMatchObject({ georeferenced: true, crsName: '', epsg: 0 });
  });

  it('refuses other files', async () => {
    const text = new TextEncoder().encode('LASF'.padEnd(400, 'x')).buffer;
    await expect(parseTiff(bufferSource(text), 'a.laz', 400)).rejects.toThrow(TiffReadError);
    const truncated = tiff({ fields: image(10, 10, []) }).slice(0, 12);
    await expect(parseTiff(bufferSource(truncated), 'a.tif', 12)).rejects.toThrow(TiffReadError);
  });
});
