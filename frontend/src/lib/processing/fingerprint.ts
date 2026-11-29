/**
 * Identity of a large file without reading it whole, the same value the processing service computes
 * for its own files (processing-api/raven_api/fingerprint.py). A job names its GeoTIFFs by it, so a
 * file the user picks here is matched to the copy on the GPU machine and never uploaded.
 *
 * "v1:<size>:<sha256>". Files up to 4 MiB are hashed whole; larger ones over their first MiB, 15
 * samples of 64 KiB spread evenly between, and their last MiB: about 3 MiB read for any size.
 */

const WHOLE = 4 << 20;
const EDGE = 1 << 20;
const SAMPLE = 64 << 10;
const SAMPLES = 15;

/** The [offset, length] pieces hashed, in order. */
export function fingerprintRanges(size: number): [number, number][] {
  if (size <= WHOLE) return [[0, size]];
  const middle: [number, number][] = [];
  for (let k = 1; k <= SAMPLES; k++) middle.push([Math.floor((k * (size - SAMPLE)) / (SAMPLES + 1)), SAMPLE]);
  return [[0, EDGE], ...middle, [size - EDGE, EDGE]];
}

export async function fingerprint(file: Blob): Promise<string> {
  const ranges = fingerprintRanges(file.size);
  const parts = await Promise.all(ranges.map(([o, n]) => file.slice(o, o + n).arrayBuffer()));
  const joined = new Uint8Array(parts.reduce((sum, p) => sum + p.byteLength, 0));
  let at = 0;
  for (const p of parts) {
    joined.set(new Uint8Array(p), at);
    at += p.byteLength;
  }
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', joined));
  return `v1:${file.size}:${[...digest].map((b) => b.toString(16).padStart(2, '0')).join('')}`;
}
