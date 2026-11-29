import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import type { GridSpec } from './bundle.ts';
import { gridCloud } from './cloud.ts';

// laz-perf allocates inside getPoint; when that grows its WebAssembly memory, every view on the old buffer is
// detached. Force that growth on the first point so the test does not depend on the heap's state.
vi.mock('laz-perf', async (importOriginal) => {
  const m = await importOriginal<typeof import('laz-perf')>();
  return {
    ...m,
    createLazPerf: async (o?: object) => {
      const lp = await m.createLazPerf(o);
      const Chunk = lp.ChunkDecoder;
      let grown = false;
      lp.ChunkDecoder = function () {
        const d = new Chunk();
        const get = d.getPoint.bind(d);
        d.getPoint = (p: number) => {
          if (!grown) {
            grown = true;
            lp._malloc(64 << 20);
          }
          return get(p);
        };
        return d;
      } as unknown as typeof Chunk;
      return lp;
    },
  };
});

const LAZ = 'D:/Cluade_WS/Hackathon_CTRL/sample-clouds/autzen_2026-11-05.laz';
describe.skipIf(!existsSync(LAZ))('gridCloud LAZ when the decoder grows its memory', () => {
  it('still reads every point', async () => {
    const grid: GridSpec = { cellM: 1, x0: 636001, y0: 849498, width: 1180, height: 564 };
    const g = await gridCloud(new Blob([readFileSync(LAZ)]), grid);
    expect(g.points).toBe(110000);
    expect(g.inGrid).toBe(110000);
  });
});
