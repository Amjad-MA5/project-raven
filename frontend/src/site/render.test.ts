import { describe, expect, it } from 'vitest';
import type { GridSpec } from './bundle.ts';
import { heatmap, hillshade, stateImage } from './render.ts';

const g: GridSpec = { cellM: 1, x0: 0, y0: 3, width: 3, height: 3 };
const alpha = (d: Uint8ClampedArray) => Array.from({ length: d.length / 4 }, (_, i) => d[i * 4 + 3]);

describe('render', () => {
  it('hillshade ignores no-data cells', () => {
    const dem = Float32Array.from([1, 1, 1, 1, NaN, 2, 1, 2, 3]);
    const img = hillshade(dem, g);
    expect(img.width).toBe(3);
    expect(img.height).toBe(3);
    expect(alpha(img.data)).toEqual([255, 255, 255, 255, 0, 255, 255, 255, 255]);
  });

  it('heatmap shows cut blue and fill red beyond the deadband only', () => {
    const dz = Float32Array.from([-1, 0.05, 1, NaN]);
    const img = heatmap(dz, new Uint8Array([1, 1, 1, 1]), 0.1);
    const px = (i: number) => Array.from(img.data.slice(i * 4, i * 4 + 4));
    expect(px(0)[2]).toBeGreaterThan(px(0)[0]);
    expect(px(2)[0]).toBeGreaterThan(px(2)[2]);
    expect(alpha(img.data)).toEqual([px(0)[3], 0, px(2)[3], 0]);
    expect(px(0)[3]).toBeGreaterThan(0);
  });

  it("stateImage uses compare.py's legend and leaves no-data transparent", () => {
    const img = stateImage(new Uint8Array([3, 5]));
    expect(Array.from(img.data.slice(0, 3))).toEqual([0xc0, 0x39, 0x2b]);
    expect(img.data[7]).toBe(0);
  });
});
