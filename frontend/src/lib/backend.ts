/**
 * Processing on Raven's local server (docs/superpowers/specs/2026-11-29-any-site-backend-design.md): the design
 * surfaces and flights are uploaded, the server builds the site bundle, and the app loads it from `siteUrl`.
 */
import { STAGES, type Progress } from './pipeline.ts';

/** The server refused a request or reported a failed run. */
export class BackendError extends Error {}

/** The server's live top view of the site while it processes; row 0 of the grid is its north edge. */
export interface SitePreview {
  seq: number;
  grid: { x0: number; y0: number; cell: number; w: number; h: number };
  /** Ground height per cell in m, NaN where there is no data yet. */
  z: Float32Array | null;
  zRange: [number, number] | null;
  /** Current minus first flight in m, NaN outside the design. */
  dz: Float32Array | null;
  outline: [number, number][][] | null;
  axis: [number, number][] | null;
  ticks: [number, number, string][] | null;
  machines: [number, number][] | null;
  flight: string | null;
}

type PreviewJson = Omit<SitePreview, 'z' | 'dz'> & { z?: string | null; dz?: string | null };

const floats = (b64?: string | null) => (b64 ? new Float32Array(Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer) : null);

/** The preview as the server sends it, with the base64 little-endian float grids decoded. */
export function decodePreview(json: PreviewJson): SitePreview {
  return {
    seq: json.seq,
    grid: json.grid,
    z: floats(json.z),
    zRange: json.zRange ?? null,
    dz: floats(json.dz),
    outline: json.outline ?? null,
    axis: json.axis ?? null,
    ticks: json.ticks ?? null,
    machines: json.machines ?? null,
    flight: json.flight ?? null,
  };
}

const POLL_MS = 500;

const wait = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    signal?.throwIfAborted();
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener('abort', () => { clearTimeout(timer); reject(signal.reason); }, { once: true });
  });

export async function runBackend(
  input: { design: File[]; flights: { file: Blob; name: string; date: string }[]; project?: { name: string; number: string } },
  onProgress: (p: Progress) => void,
  signal?: AbortSignal,
  base = '/api',
  onPreview?: (p: SitePreview) => void,
): Promise<{ jobId: string; siteUrl: string }> {
  const call = async (path: string, init: RequestInit = {}) => {
    const r = await fetch(`${base}${path}`, { ...init, signal });
    if (!r.ok) throw new BackendError((await r.text().catch(() => '')) || `HTTP ${r.status}`);
    return r;
  };

  const { id } = (await (await call('/jobs', { method: 'POST' })).json()) as { id: string };

  // Uploading counts as the first step; fetch reports no progress within a file, so it grows per file.
  const files = [...input.design.map((f) => ({ file: f as Blob, name: f.name })), ...input.flights];
  const total = files.reduce((s, f) => s + f.file.size, 0) || 1;
  let sent = 0;
  const upload = (fraction: number) => onProgress({ stage: 0, fraction, overall: fraction / STAGES.length, done: false });
  upload(0);
  for (const f of files) {
    await call(`/jobs/${id}/files/${encodeURIComponent(f.name)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: f.file,
    });
    sent += f.file.size;
    upload(sent / total);
  }

  await call(`/jobs/${id}/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      design: input.design.map((f) => f.name),
      flights: input.flights.map(({ name, date }) => ({ name, date })),
      project: input.project,
    }),
  });

  // The preview is a nicety: a failed fetch is skipped and tried again on the next poll.
  let seenSeq = 0;
  const preview = async (seq = 0) => {
    if (!onPreview || seq <= seenSeq) return;
    try {
      const p = decodePreview(await (await call(`/jobs/${id}/preview`)).json());
      seenSeq = seq;
      onPreview(p);
    } catch (e) {
      if (signal?.aborted) throw e;
    }
  };

  for (;;) {
    const s = (await (await call(`/jobs/${id}`)).json()) as { state: string; stage: number; fraction: number; error?: string; preview_seq?: number };
    if (s.state === 'error') throw new BackendError(s.error || 'error');
    await preview(s.preview_seq);
    // The caller reports completion once it has loaded the site.
    if (s.state === 'done') return { jobId: id, siteUrl: `${base}/jobs/${id}/site/` };
    const stage = Math.min(s.stage ?? 0, STAGES.length - 1);
    const fraction = s.fraction ?? 0;
    onProgress({ stage, fraction, overall: (stage + fraction) / STAGES.length, done: false });
    await wait(POLL_MS, signal);
  }
}
