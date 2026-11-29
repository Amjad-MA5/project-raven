/**
 * Point cloud → bundle grid, in the browser. Rules mirror abhay_core/analysis/grid_clouds.py and
 * export_site_bundle.py `load_dem`: every point counts, mean z per cell, NaN below MINPTS. Files are read in
 * pieces (never whole); LAZ is decoded chunk by chunk with laz-perf using the file's chunk table.
 */
import { createLazPerf, type LazPerf } from 'laz-perf';
import wasmUrl from 'laz-perf/lib/web/laz-perf.wasm?url';
import type { GridSpec } from './bundle.ts';

export const MINPTS = 4;
export interface CloudGrid { dem: Float32Array; points: number; inGrid: number }

const PIECE = 8 << 20;
const YIELD_MS = 25;

let lazPerf: Promise<LazPerf> | undefined;
// Node (vitest) finds the wasm beside laz-perf's node build; the browser needs Vite's hashed asset URL.
const loadLazPerf = () =>
  (lazPerf ??= createLazPerf(typeof window === 'undefined' ? {} : { locateFile: () => wasmUrl }));

const view = async (file: Blob, from: number, to: number) => new DataView(await file.slice(from, to).arrayBuffer());
const aborted = () => new DOMException('Aborted', 'AbortError');

/** Stream a LAS or LAZ file and average every point's z into the bundle grid. Cells with < MINPTS points are NaN. */
export async function gridCloud(
  file: Blob,
  grid: GridSpec,
  onProgress?: (fraction: number) => void,
  signal?: AbortSignal,
): Promise<CloudGrid> {
  if (signal?.aborted) throw aborted();
  const h = await view(file, 0, 375);
  if (h.byteLength < 227 || h.getUint32(0, true) !== 0x4653414c) throw new Error('not_las');
  const headerSize = h.getUint16(94, true);
  const dataOffset = h.getUint32(96, true);
  const rawFmt = h.getUint8(104);
  const recLen = h.getUint16(105, true);
  const total = h.getUint8(25) >= 4 ? Number(h.getBigUint64(247, true)) : h.getUint32(107, true);
  const [sx, sy, sz] = [0, 1, 2].map((k) => h.getFloat64(131 + 8 * k, true));
  const [ox, oy, oz] = [0, 1, 2].map((k) => h.getFloat64(155 + 8 * k, true));

  const { cellM, x0, y0, width, height } = grid;
  const count = new Uint32Array(width * height);
  const sum = new Float64Array(width * height);
  let inGrid = 0;
  const add = (v: DataView, at: number) => {
    const col = Math.floor((v.getInt32(at, true) * sx + ox - x0) / cellM);
    const row = Math.floor((y0 - (v.getInt32(at + 4, true) * sy + oy)) / cellM);
    // Written so NaN (a bad grid or coordinate) fails the check too.
    if (!(col >= 0 && row >= 0 && col < width && row < height)) return;
    const i = row * width + col;
    count[i]++;
    sum[i] += v.getInt32(at + 8, true) * sz + oz;
    inGrid++;
  };

  let last = performance.now();
  const progress = async (done: number) => {
    onProgress?.(total ? done / total : 1);
    if (performance.now() - last > YIELD_MS) {
      await new Promise((r) => setTimeout(r, 0));
      last = performance.now();
    }
    if (signal?.aborted) throw aborted();
  };

  if (rawFmt & 0xc0) {
    await streamLaz(file, { headerSize, nVlr: h.getUint32(100, true), dataOffset, fmt: rawFmt & 0x3f, recLen, total }, add, progress);
  } else {
    const per = Math.max(1, Math.floor(PIECE / recLen));
    for (let done = 0; done < total; ) {
      const n = Math.min(per, total - done);
      const v = await view(file, dataOffset + done * recLen, dataOffset + (done + n) * recLen);
      if (v.byteLength < n * recLen) throw new Error('las_truncated');
      for (let k = 0; k < n; k++) add(v, k * recLen);
      await progress((done += n));
    }
  }

  const dem = new Float32Array(width * height);
  for (let i = 0; i < dem.length; i++) dem[i] = count[i] < MINPTS ? NaN : sum[i] / count[i];
  return { dem, points: total, inGrid };
}

// --- LAZ -------------------------------------------------------------------------------------------------

interface LazHeader { headerSize: number; nVlr: number; dataOffset: number; fmt: number; recLen: number; total: number }

async function streamLaz(
  file: Blob,
  h: LazHeader,
  add: (v: DataView, at: number) => void,
  progress: (done: number) => Promise<void>,
) {
  const vlrs = await view(file, h.headerSize, h.dataOffset);
  let compressor = 0;
  let chunkSize = 0;
  for (let o = 0, k = 0; k < h.nVlr && o + 54 <= vlrs.byteLength; k++) {
    if (vlrs.getUint16(o + 18, true) === 22204) {
      compressor = vlrs.getUint16(o + 54, true);
      chunkSize = vlrs.getUint32(o + 54 + 12, true);
    }
    o += 54 + vlrs.getUint16(o + 20, true);
  }
  if (compressor !== 2 && compressor !== 3) throw new Error('laz_unsupported');

  // A writer that could not seek back leaves -1 here and puts the offset in the file's last 8 bytes.
  let tableAt = Number((await view(file, h.dataOffset, h.dataOffset + 8)).getBigInt64(0, true));
  if (tableAt === -1) tableAt = Number((await view(file, file.size - 8, file.size)).getBigInt64(0, true));
  const nChunks = (await view(file, tableAt, tableAt + 8)).getUint32(4, true);
  const table = new Uint8Array(await file.slice(tableAt + 8, tableAt + 8 + 24 * nChunks + 16).arrayBuffer());
  const { counts, sizes } = chunkTable(table, nChunks, chunkSize === 0xffffffff ? 0 : chunkSize, h.total);

  const lp = await loadLazPerf();
  const pt = lp._malloc(h.recLen);
  let buf = 0;
  let cap = 0;
  try {
    let start = h.dataOffset + 8;
    let done = 0;
    for (let c = 0; c < nChunks; ) {
      let end = c;
      let bytes = 0;
      do bytes += sizes[end++];
      while (end < nChunks && bytes + sizes[end] <= PIECE);
      const data = new Uint8Array(await file.slice(start, start + bytes).arrayBuffer());
      if (data.length < bytes) throw new Error('laz_truncated');
      // The arithmetic decoder may read a few bytes past a chunk's end.
      if (bytes + 16 > cap) {
        lp._free(buf);
        buf = lp._malloc((cap = bytes + 16));
      }
      lp.HEAPU8.fill(0, buf + bytes, buf + bytes + 16);
      lp.HEAPU8.set(data, buf);
      for (let off = 0; c < end; off += sizes[c++]) {
        const d = new lp.ChunkDecoder();
        try {
          d.open(h.fmt, h.recLen, buf + off);
          let v = new DataView(lp.HEAPU8.buffer, pt, 12);
          for (let k = 0; k < counts[c]; k++) {
            d.getPoint(pt);
            // getPoint may allocate; if that grew the wasm memory, the old buffer (and v) is detached.
            if (v.buffer !== lp.HEAPU8.buffer) v = new DataView(lp.HEAPU8.buffer, pt, 12);
            add(v, 0);
          }
        } finally {
          d.delete();
        }
        await progress((done += counts[c]));
      }
      start += bytes;
    }
  } finally {
    lp._free(buf);
    lp._free(pt);
  }
}

/**
 * LASzip's chunk table: per chunk a point count (variable-size chunks only) and a byte size, each coded as a
 * delta to the previous chunk's value with an IntegerCompressor(32 bits, 2 contexts) over an arithmetic coder.
 */
function chunkTable(b: Uint8Array, n: number, chunkSize: number, total: number) {
  const dec = new Decoder(b);
  const value = intDecoder(dec, 2);
  const counts: number[] = [];
  const sizes: number[] = [];
  let pc = 0;
  let pb = 0;
  for (let i = 0; i < n; i++) {
    counts.push(chunkSize ? Math.min(chunkSize, total - i * chunkSize) : (pc = value(pc, 0)));
    sizes.push((pb = value(pb, 1)));
  }
  return { counts, sizes };
}

// Port of LASzip's ArithmeticDecoder / ArithmeticModel / ArithmeticBitModel / IntegerCompressor (decode side).
// All state is uint32; every product below stays under 2^32, so plain doubles are exact.

const MIN_LEN = 1 << 24;

class BitModel {
  p0 = 1 << 12;
  n0 = 1;
  n = 2;
  cycle = 4;
  left = 4;
  update() {
    if ((this.n += this.cycle) > 1 << 13) {
      this.n = (this.n + 1) >>> 1;
      this.n0 = (this.n0 + 1) >>> 1;
      if (this.n0 === this.n) this.n++;
    }
    this.p0 = (this.n0 * Math.floor(0x80000000 / this.n)) >>> 18;
    this.left = this.cycle = Math.min((5 * this.cycle) >>> 2, 64);
  }
}

class SymModel {
  dist: Uint32Array;
  cnt: Uint32Array;
  table?: Uint32Array;
  shift = 0;
  total = 0;
  cycle: number;
  left = 0;
  constructor(readonly symbols: number) {
    this.dist = new Uint32Array(symbols);
    this.cnt = new Uint32Array(symbols).fill(1);
    if (symbols > 16) {
      let bits = 3;
      while (symbols > 1 << (bits + 2)) bits++;
      this.table = new Uint32Array((1 << bits) + 2);
      this.shift = 15 - bits;
    }
    this.cycle = symbols;
    this.update();
    this.left = this.cycle = (symbols + 6) >>> 1;
  }
  update() {
    if ((this.total += this.cycle) > 1 << 15) {
      this.total = 0;
      for (let k = 0; k < this.symbols; k++) this.total += this.cnt[k] = (this.cnt[k] + 1) >>> 1;
    }
    const scale = Math.floor(0x80000000 / this.total);
    const t = this.table;
    let sum = 0;
    let s = 0;
    for (let k = 0; k < this.symbols; k++) {
      this.dist[k] = (scale * sum) >>> 16;
      sum += this.cnt[k];
      if (t) for (const w = this.dist[k] >>> this.shift; s < w; ) t[++s] = k - 1;
    }
    if (t) {
      t[0] = 0;
      while (s < t.length - 1) t[++s] = this.symbols - 1;
    }
    this.left = this.cycle = Math.min((5 * this.cycle) >>> 2, (this.symbols + 6) << 3);
  }
}

class Decoder {
  len = 0xffffffff;
  val: number;
  at = 4;
  constructor(readonly b: Uint8Array) {
    this.val = ((b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3]) >>> 0;
  }
  private renorm() {
    do {
      this.val = ((this.val << 8) | (this.b[this.at++] ?? 0)) >>> 0;
      this.len = (this.len << 8) >>> 0;
    } while (this.len < MIN_LEN);
  }
  bit(m: BitModel) {
    const x = m.p0 * (this.len >>> 13);
    const one = this.val >= x;
    if (one) {
      this.val -= x;
      this.len -= x;
    } else {
      this.len = x;
      m.n0++;
    }
    if (this.len < MIN_LEN) this.renorm();
    if (--m.left === 0) m.update();
    return one ? 1 : 0;
  }
  sym(m: SymModel) {
    let y = this.len;
    let x = 0;
    let s = 0;
    let n = m.symbols;
    this.len >>>= 15;
    if (m.table) {
      const dv = Math.floor(this.val / this.len);
      const t = dv >>> m.shift;
      s = m.table[t];
      n = m.table[t + 1] + 1;
      while (n > s + 1) {
        const k = (s + n) >>> 1;
        if (m.dist[k] > dv) n = k;
        else s = k;
      }
      x = m.dist[s] * this.len;
      if (s !== m.symbols - 1) y = m.dist[s + 1] * this.len;
    } else {
      let k = n >>> 1;
      do {
        const z = this.len * m.dist[k];
        if (z > this.val) {
          n = k;
          y = z;
        } else {
          s = k;
          x = z;
        }
      } while ((k = (s + n) >>> 1) !== s);
    }
    this.val -= x;
    this.len = y - x;
    if (this.len < MIN_LEN) this.renorm();
    m.cnt[s]++;
    if (--m.left === 0) m.update();
    return s;
  }
  bits(k: number): number {
    if (k > 19) {
      const lo = this.bits(16);
      return this.bits(k - 16) * 0x10000 + lo;
    }
    this.len >>>= k;
    const s = Math.floor(this.val / this.len);
    this.val -= this.len * s;
    if (this.len < MIN_LEN) this.renorm();
    return s;
  }
}

/** IntegerCompressor(dec, 32, contexts) with bits_high 8: returns decompress(pred, context). */
function intDecoder(dec: Decoder, contexts: number) {
  const kModels = Array.from({ length: contexts }, () => new SymModel(33));
  const bit0 = new BitModel();
  const corr = Array.from({ length: 32 }, (_, k) => new SymModel(1 << Math.min(Math.max(k, 1), 8)));
  return (pred: number, context: number) => {
    const k = dec.sym(kModels[context]);
    let c: number;
    if (k === 0) c = dec.bit(bit0);
    else if (k < 32) {
      c = k <= 8 ? dec.sym(corr[k]) : dec.sym(corr[k]) * 2 ** (k - 8) + dec.bits(k - 8);
      c = c >= 2 ** (k - 1) ? c + 1 : c - (2 ** k - 1);
    } else c = -0x80000000;
    return (pred + c) | 0;
  };
}
