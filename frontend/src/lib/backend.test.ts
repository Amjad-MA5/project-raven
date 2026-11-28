import { afterEach, describe, expect, it, vi } from 'vitest';
import { BackendError, decodePreview, runBackend, type SitePreview } from './backend.ts';
import { STAGES, type Progress } from './pipeline.ts';

type Status = { state: string; stage: number; fraction: number; error?: string; preview_seq?: number };

/** A fake processing server: records requests and answers each status poll with the next status. */
function fakeServer(statuses: Status[], preview: (n: number) => Response = () => new Response('not found', { status: 404 })) {
  const puts = new Map<string, number>();
  let runBody: unknown;
  let polls = 0;
  let previews = 0;
  vi.stubGlobal('fetch', async (url: string, init: RequestInit = {}) => {
    init.signal?.throwIfAborted();
    const method = init.method ?? 'GET';
    const json = (v: unknown) => new Response(JSON.stringify(v), { status: 200 });
    if (method === 'POST' && url === '/api/jobs') return json({ id: 'j1' });
    const file = /^\/api\/jobs\/j1\/files\/(.+)$/.exec(url);
    if (method === 'PUT' && file) {
      puts.set(decodeURIComponent(file[1]), (init.body as Blob).size);
      return new Response('', { status: 200 });
    }
    if (method === 'POST' && url === '/api/jobs/j1/run') {
      runBody = JSON.parse(init.body as string);
      return json({});
    }
    if (method === 'GET' && url === '/api/jobs/j1') return json(statuses[Math.min(polls++, statuses.length - 1)]);
    if (method === 'GET' && url === '/api/jobs/j1/preview') return preview(++previews);
    return new Response('not found', { status: 404 });
  });
  return { puts, runBody: () => runBody, polls: () => polls, previews: () => previews };
}

const input = () => ({
  design: [new File(['<LandXML/>'], 'road design.xml')],
  flights: [
    { file: new Blob([new Uint8Array(30)]), name: 'a.laz', date: '2026-10-01' },
    { file: new Blob([new Uint8Array(70)]), name: 'b.laz', date: '2026-11-01' },
  ],
  project: { name: 'B12', number: '7' },
});

afterEach(() => vi.unstubAllGlobals());

const b64 = (values: number[]) => btoa(String.fromCharCode(...new Uint8Array(new Float32Array(values).buffer)));
const previewJson = (seq: number): Parameters<typeof decodePreview>[0] => ({
  seq,
  grid: { x0: 100, y0: 200, cell: 2, w: 2, h: 1 },
  z: b64([12.5, NaN]),
  zRange: [10, 14],
  dz: null,
  outline: [[[100, 200], [104, 200], [104, 198]]],
  axis: null,
  ticks: null,
  machines: [[101, 199]],
  flight: '2026-01-15',
});

describe('runBackend', () => {
  it('uploads the files, starts the run, reports progress and resolves with the site url', async () => {
    const server = fakeServer([
      { state: 'running', stage: 3, fraction: 0.5 },
      { state: 'done', stage: 8, fraction: 1 },
    ]);
    const seen: Progress[] = [];
    const result = await runBackend(input(), (p) => seen.push(p));

    expect(result).toEqual({ jobId: 'j1', siteUrl: '/api/jobs/j1/site/' });
    expect([...server.puts]).toEqual([['road design.xml', 10], ['a.laz', 30], ['b.laz', 70]]);
    expect(server.runBody()).toEqual({
      design: ['road design.xml'],
      flights: [{ name: 'a.laz', date: '2026-10-01' }, { name: 'b.laz', date: '2026-11-01' }],
      project: { name: 'B12', number: '7' },
    });
    const uploads = seen.filter((p) => p.stage === 0).map((p) => p.fraction);
    expect(uploads.at(-1)).toBe(1);
    expect(uploads).toEqual([...uploads].sort((a, b) => a - b));
    expect(seen).toContainEqual({ stage: 3, fraction: 0.5, overall: 3.5 / STAGES.length, done: false });
    expect(seen.every((p) => !p.done)).toBe(true);
  });

  it('rejects with the backend error when the run fails', async () => {
    fakeServer([{ state: 'error', stage: 4, fraction: 0, error: 'no TIN surface' }]);
    const run = runBackend(input(), () => {});
    await expect(run).rejects.toBeInstanceOf(BackendError);
    await expect(run).rejects.toThrow('no TIN surface');
  });

  it('rejects with BackendError on an HTTP error', async () => {
    vi.stubGlobal('fetch', async () => new Response('busy', { status: 503 }));
    await expect(runBackend(input(), () => {})).rejects.toBeInstanceOf(BackendError);
  });

  it('stops with an AbortError when aborted while polling', async () => {
    const server = fakeServer([{ state: 'running', stage: 1, fraction: 0 }]);
    const ctl = new AbortController();
    const run = runBackend(input(), (p) => p.stage === 1 && ctl.abort(), ctl.signal);
    await expect(run).rejects.toMatchObject({ name: 'AbortError' });
    expect(server.polls()).toBe(1);
  });

  it('fetches the preview when its sequence number grows, and once more on done', async () => {
    const server = fakeServer(
      [
        { state: 'running', stage: 0, fraction: 0.2, preview_seq: 0 },
        { state: 'running', stage: 0, fraction: 0.5, preview_seq: 1 },
        { state: 'running', stage: 1, fraction: 0, preview_seq: 1 },
        { state: 'done', stage: 8, fraction: 1, preview_seq: 2 },
      ],
      (n) => new Response(JSON.stringify(previewJson(n)), { status: 200 }),
    );
    const seen: SitePreview[] = [];
    await runBackend(input(), () => {}, undefined, '/api', (p) => seen.push(p));
    expect(server.previews()).toBe(2);
    expect(seen.map((p) => p.seq)).toEqual([1, 2]);
    expect(seen[0].flight).toBe('2026-01-15');
    expect(seen[0].machines).toEqual([[101, 199]]);
  });

  it('keeps running when the preview fails, and retries it on the next poll', async () => {
    const server = fakeServer(
      [
        { state: 'running', stage: 0, fraction: 0.5, preview_seq: 1 },
        { state: 'running', stage: 2, fraction: 0, preview_seq: 1 },
        { state: 'done', stage: 8, fraction: 1, preview_seq: 1 },
      ],
      (n) => (n === 1 ? new Response('boom', { status: 500 }) : new Response(JSON.stringify(previewJson(1)), { status: 200 })),
    );
    const seen: SitePreview[] = [];
    const result = await runBackend(input(), () => {}, undefined, '/api', (p) => seen.push(p));
    expect(result.siteUrl).toBe('/api/jobs/j1/site/');
    expect(server.previews()).toBe(2);
    expect(seen).toHaveLength(1);
  });
});

describe('decodePreview', () => {
  it('decodes the base64 float grids and fills missing pieces with null', () => {
    const p = decodePreview({ ...previewJson(3), dz: b64([-0.25, 1.5]) });
    expect(p.z).toBeInstanceOf(Float32Array);
    expect(p.z![0]).toBe(12.5);
    expect(Number.isNaN(p.z![1])).toBe(true);
    expect([...p.dz!]).toEqual([-0.25, 1.5]);
    const bare = decodePreview({ seq: 1, grid: { x0: 0, y0: 0, cell: 1, w: 0, h: 0 } } as ReturnType<typeof previewJson>);
    expect(bare).toMatchObject({ z: null, dz: null, zRange: null, outline: null, axis: null, ticks: null, machines: null, flight: null });
  });
});
