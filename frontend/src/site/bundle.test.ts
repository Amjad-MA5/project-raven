import { describe, expect, it } from 'vitest';
import { decodeI16, loadBundleFromFiles, SiteBundleError } from './bundle.ts';

const i16 = (values: number[]) => new Int16Array(values).buffer;

const siteJson = (width = 2, height = 1) =>
  JSON.stringify({
    version: 1,
    crs: 'EPSG:25832',
    project: { name: 'Test', number: '1' },
    grid: { cell_m: 1, x0: 0, y0: 1, width, height, encoding: 'int16-cm', base_z: 100 },
    design: { okd: 'okd.i16', ep: 'ep.i16', outline_okd: [], outline_ep: [], axis: [[0, 0, 0], [0, 10, 10]] },
    flights: [{ id: 'f1', date: '2026-01-01', dem: 'dem_f1.i16' }],
    quality: [{ from: 'f0', to: 'f1', bias_m: 0.01, nmad_m: 0.02, coverage_pct: 99 }],
    objects: [],
  });

const file = (name: string, body: BlobPart) => new File([body], name);

async function codeOf(p: Promise<unknown>): Promise<string> {
  try {
    await p;
    return 'resolved';
  } catch (e) {
    return e instanceof SiteBundleError ? e.code : String(e);
  }
}

describe('site bundle', () => {
  it('decodes int16 centimetres with no-data', () => {
    expect(Array.from(decodeI16(i16([-32768, 0, 150, -20]), 100))).toEqual([NaN, 100, 101.5, 99.8].map((v) => (Number.isNaN(v) ? NaN : Math.fround(v))));
  });

  it('needs site.json', async () => {
    expect(await codeOf(loadBundleFromFiles([file('okd.i16', i16([0, 0]))]))).toBe('no_site_json');
  });

  it('refuses a raster of the wrong size', async () => {
    const files = [file('site.json', siteJson()), file('okd.i16', i16([0])), file('ep.i16', i16([0, 0])), file('dem_f1.i16', i16([0, 0]))];
    expect(await codeOf(loadBundleFromFiles(files))).toBe('size_mismatch');
  });

  it('names a missing file', async () => {
    const files = [file('site.json', siteJson()), file('okd.i16', i16([0, 0])), file('ep.i16', i16([0, 0]))];
    expect(await codeOf(loadBundleFromFiles(files))).toBe('missing_file');
  });

  it('reads a complete bundle into typed arrays with camelCase fields', async () => {
    const files = [file('site.json', siteJson()), file('okd.i16', i16([50, -32768])), file('ep.i16', i16([0, 0])), file('dem_f1.i16', i16([10, 20]))];
    const b = await loadBundleFromFiles(files);
    expect(b.grid).toEqual({ cellM: 1, x0: 0, y0: 1, width: 2, height: 1 });
    expect(b.design.okd[0]).toBeCloseTo(100.5);
    expect(Number.isNaN(b.design.okd[1])).toBe(true);
    expect(b.flights[0].dem[1]).toBeCloseTo(100.2);
    expect(b.quality[0]).toEqual({ from: 'f0', to: 'f1', biasM: 0.01, nmadM: 0.02, coveragePct: 99 });
    expect(b.design.axis).toEqual([[0, 0, 0], [0, 10, 10]]);
  });

  it('reads float32 rasters unquantized, NaN as no data', async () => {
    const json = siteJson().replace('"encoding":"int16-cm","base_z":100', '"encoding":"float32"');
    const f4 = (v: number[]) => new Float32Array(v).buffer;
    const files = [file('site.json', json), file('okd.i16', f4([100.123, NaN])), file('ep.i16', f4([0, 0])), file('dem_f1.i16', f4([1, 2]))];
    const b = await loadBundleFromFiles(files);
    expect(b.design.okd[0]).toBe(Math.fround(100.123));
    expect(Number.isNaN(b.design.okd[1])).toBe(true);
  });
});
