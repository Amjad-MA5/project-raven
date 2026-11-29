import { describe, expect, it } from 'vitest';
import { addRaster, EXAMPLE_FLIGHTS, flightRasters, removeRaster } from './flights.ts';
import type { RasterFile } from './geotiff.ts';

const { elevation, orthophoto } = EXAMPLE_FLIGHTS.current as Required<typeof EXAMPLE_FLIGHTS.current>;
const raster = (over: Partial<RasterFile>): RasterFile => ({ ...elevation, ...over });

describe('flight GeoTIFFs', () => {
  it('takes one elevation model and one orthophoto, the later file replacing one of its kind', () => {
    let f = addRaster(undefined, elevation);
    f = addRaster(f, orthophoto);
    expect(flightRasters(f).map((r) => r.kind)).toEqual(['elevation', 'orthophoto']);
    const newer = raster({ fileName: 'K158_2026-11-05_DOM_v2.tif' });
    f = addRaster(f, newer);
    expect(f.elevation).toBe(newer);
    expect(f.orthophoto).toBe(orthophoto);
  });

  it('keeps the date once set, and takes it from a later file while unknown', () => {
    expect(addRaster(undefined, raster({ date: '' })).date).toBe('');
    expect(addRaster({ date: '' }, raster({ date: '2026-11-05' })).date).toBe('2026-11-05');
    expect(addRaster({ date: '2026-11-04' }, raster({ date: '2026-11-05' })).date).toBe('2026-11-04');
  });

  it('removes a file, and the flight with its last one', () => {
    const f = addRaster(addRaster(undefined, elevation), orthophoto);
    const rest = removeRaster(f, 'elevation')!;
    expect(flightRasters(rest)).toEqual([orthophoto]);
    expect(removeRaster(rest, 'orthophoto')).toBeUndefined();
  });
});
