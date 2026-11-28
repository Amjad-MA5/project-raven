import { afterEach, describe, expect, it, vi } from 'vitest';
import { BackendError, runBackend } from './backend.ts';
import { STAGES, type Progress } from './pipeline.ts';

type Status = { state: string; stage: number; fraction: number; error?: string };

/** A fake processing server: records requests and answers each status poll with the next status. */
function fakeServer(statuses: Status[]) {
  const puts = new Map<string, number>();
  let runBody: unknown;
  let polls = 0;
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
    return new Response('not found', { status: 404 });
  });
  return { puts, runBody: () => runBody, polls: () => polls };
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
});
