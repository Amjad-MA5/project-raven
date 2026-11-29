import { describe, expect, it, vi } from 'vitest';
import { EXAMPLE_FLIGHTS, type Flight } from '../flights.ts';
import { parseMeasurementJson } from '../measurements.ts';
import { exampleContract, readExample } from '../testData.ts';
import { rasterFromService, serviceClient, ServiceError, type JobEvidence, type JobStatus, type ServiceClient } from './api.ts';
import { evidenceSections } from './evidence.ts';
import { fingerprint, fingerprintRanges } from './fingerprint.ts';
import { jobRequest } from './request.ts';
import { serviceRun, updateFromStatus, type RunUpdate } from './run.ts';

// Shared with processing-api/tests/test_api.py: change both together.
const VECTOR_BIG = 'v1:9437191:648613ac4b8e77433f1a539ab69a8b9d2a0338e64819f0444ae2e5fc2edc249d';
const VECTOR_MID = 'v1:3145733:b01669d77761c4dfdfc8fb927821087bcf5c9ef1f917c4f1f8504e529f19edab';
const VECTOR_SMALL = 'v1:5:092cda390b47416151199357c71b71d07dbc1fc70a57399d2c91fe246691112c';
const pattern = (n: number) => Uint8Array.from({ length: n }, (_, i) => i % 251);

describe('fingerprint', () => {
  it('matches the processing service on the shared vectors', async () => {
    expect(await fingerprint(new Blob([pattern((9 << 20) + 7)]))).toBe(VECTOR_BIG);
    expect(await fingerprint(new Blob([pattern((3 << 20) + 5)]))).toBe(VECTOR_MID);
    expect(await fingerprint(new Blob([new TextEncoder().encode('raven')]))).toBe(VECTOR_SMALL);
  });

  it('reads about 3 MiB of a large file, spread over the whole of it', () => {
    const ranges = fingerprintRanges(8_200_000_000);
    expect(ranges).toHaveLength(17);
    expect(ranges.reduce((s, [, n]) => s + n, 0)).toBe(2 * (1 << 20) + 15 * (64 << 10));
    expect(ranges[0][0]).toBe(0);
    expect(ranges[16][0] + ranges[16][1]).toBe(8_200_000_000);
  });
});

const withPrints = (f: Flight, tag: string): Flight => ({
  ...f,
  ...(f.elevation && { elevation: { ...f.elevation, fingerprint: `v1:1:${tag}e` } }),
  ...(f.orthophoto && { orthophoto: { ...f.orthophoto, fingerprint: `v1:1:${tag}o` } }),
});

describe('job request', () => {
  it('names the flights by fingerprint and sends every item with its trade standard', () => {
    const req = jobRequest(
      { previous: withPrints(EXAMPLE_FLIGHTS.previous, 'p'), current: withPrints(EXAMPLE_FLIGHTS.current, 'c') },
      exampleContract(),
    );
    expect(req.flights.previous).toEqual({
      date: '2026-01-15',
      elevation: { fingerprint: 'v1:1:pe', file_name: 'K158_2026-01-15_DOM.tif', size_bytes: 298_000_000 },
    });
    expect(req.flights.current.orthophoto?.fingerprint).toBe('v1:1:co');
    expect(req.contract.project).toEqual({ name: exampleContract().projectName, number: '24-0698' });
    expect(req.contract.items).toHaveLength(11);
    expect(req.contract.items.find((i) => i.oz === '03.0020')).toMatchObject({ unit: 'Stk', qty: 38, atv: 'DIN 18306' });
  });
});

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
const HEALTH = {
  service: 'raven-processing', api_version: 1, version: '0.1.0', device: 'Tesla T4', rasters: 2, jobs_waiting: 0,
  auth_required: true, stages: [], pipeline: { id: 'k158', name: 'K158', description: '', simulated: false, stages: [] },
};

describe('service client', () => {
  it('sends the token and reads health and rasters', async () => {
    const fetchMock = vi.fn(async (url: string, _init?: RequestInit) =>
      url.endsWith('/health') ? json(HEALTH) : json({ rasters: [{ fingerprint: 'v1:1:a', file_name: 'a.tif', location: 'd/a.tif', size_bytes: 1, kind: 'orthophoto', pixel_size_m: 0.025 }] }),
    );
    const client = serviceClient('localhost:8100/', 'tok', fetchMock as unknown as typeof fetch);
    expect(client.baseUrl).toBe('http://localhost:8100');
    expect((await client.health()).device).toBe('Tesla T4');
    const [raster] = await client.rasters(true);
    expect(fetchMock.mock.calls[1][0]).toBe('http://localhost:8100/api/v1/rasters?refresh=1');
    expect((fetchMock.mock.calls[0][1] as RequestInit).headers).toMatchObject({ Authorization: 'Bearer tok' });
    expect(rasterFromService(raster)).toMatchObject({ fileName: 'a.tif', kind: 'orthophoto', pixelSizeM: 0.025, fingerprint: 'v1:1:a' });
    expect(rasterFromService({ ...raster, kind: null })).toBeNull();
  });

  it('turns failures into coded errors', async () => {
    const fail = (impl: () => Promise<Response>) => serviceClient('http://x', '', impl as unknown as typeof fetch).health();
    await expect(fail(async () => { throw new TypeError('Failed to fetch'); })).rejects.toMatchObject({ code: 'unreachable' });
    await expect(fail(async () => json({ error: { code: 'unauthorized', message: 'token' } }, 401))).rejects.toMatchObject({ code: 'unauthorized', status: 401 });
    await expect(fail(async () => new Response('<html>', { status: 502 }))).rejects.toMatchObject({ code: 'http_502' });
    await expect(fail(async () => json({ ...HEALTH, service: 'other' }))).rejects.toMatchObject({ code: 'not_raven' });
    await expect(fail(async () => json({ ...HEALTH, api_version: 2 }))).rejects.toMatchObject({ code: 'version' });
  });
});

const status = (over: Partial<JobStatus>): JobStatus => ({
  id: 'j20261129-120000-abcd', state: 'running', stage: 'read', stage_fraction: 0, overall: 0, message: '',
  stages: {}, error: null, ...over,
});

const box = (station: number, score = 0.9, counted = true) => ({
  cls: 'Arrows', score, bbox: [0, 0, 1, 1] as [number, number, number, number], centre: [0.5, 0.5] as [number, number],
  station, offset: counted ? 1 : 50, counted,
});
const EVIDENCE: JobEvidence = {
  crs: 'EPSG:25832', axis: true, section_length_m: 40, axis_length_m: 100,
  items: [
    { oz: '05.0010', flight: 'current', date: '2026-11-05', file_name: 'cur.tif', source: 'dashboard', road_map: 'pavement.tif',
      scale: 2, classes: ['Arrows'], min_score: 0.25, max_offset_m: 30,
      boxes: [box(5), box(25, 0.4), box(45), box(30, 0.9, false), box(85)] },
    { oz: '05.0010', flight: 'previous', date: '2026-01-15', file_name: 'prev.tif', source: 'dashboard', road_map: 'pavement.tif',
      scale: 2, classes: ['Arrows'], min_score: 0.25, max_offset_m: 30, boxes: [box(6)] },
  ],
};

describe('service evidence', () => {
  it('reads the evidence and treats 404 as none', async () => {
    const answer = vi.fn(async (url: string) =>
      url.endsWith('/j20261129-120000-abcd/evidence') ? json(EVIDENCE)
        : url.endsWith('/evidence') ? json({ error: { code: 'no_evidence', message: 'none' } }, 404)
          : json({ error: { code: 'not_done', message: 'running' } }, 409));
    const client = serviceClient('http://x', '', answer as unknown as typeof fetch);
    await expect(client.evidence('j20261129-120000-abcd')).resolves.toEqual(EVIDENCE);
    await expect(client.evidence('j20261129-120000-zzzz')).resolves.toBeNull();
    const busy = serviceClient('http://x', '', (async () => json({ error: { code: 'not_done', message: 'running' } }, 409)) as unknown as typeof fetch);
    await expect(busy.evidence('j1')).rejects.toMatchObject({ code: 'not_done', status: 409 });
  });

  it('counts per section like the bill, and a higher score only hides boxes', () => {
    const sections = evidenceSections(EVIDENCE, 0);
    expect(sections.map((s) => [s.oz, s.from, s.to, s.previous, s.current])).toEqual([
      ['05.0010', 0, 40, 1, 2],
      ['05.0010', 40, 80, 0, 1],
      ['05.0010', 80, 100, 0, 1],
    ]);
    expect(evidenceSections(EVIDENCE, 0.5).map((s) => s.current)).toEqual([1, 1, 1]);
    const flat = evidenceSections({ ...EVIDENCE, axis: false, section_length_m: null, axis_length_m: null }, 0);
    expect(flat.map((s) => [s.from, s.to, s.previous, s.current])).toEqual([[null, null, 1, 4]]);
  });
});

describe('service run', () => {
  it('maps the service stages onto Raven steps, with skipped ones and the queue', () => {
    const u = updateFromStatus(status({
      stage: 'detect', stage_fraction: 0.5,
      stages: { align: { state: 'skipped', fraction: 1, message: 'not built yet' }, detect: { state: 'running', fraction: 0.5, message: 'tile 3 of 6' } },
    }));
    expect(u.progress).toEqual({ stage: 3, fraction: 0.5, overall: 3.5 / 8, done: false });
    expect(u.skipped).toEqual(['align']);
    expect(u.messages.detect).toBe('tile 3 of 6');
    expect(updateFromStatus(status({ state: 'queued', stage: null, queue_position: 2 })).queuePosition).toBe(2);
    expect(updateFromStatus(status({ state: 'done', stage: null })).progress.stage).toBe(7);
  });

  const fakeClient = (
    statuses: JobStatus[],
    resultText = readExample('K158_Aufmass_Beispiel.json'),
    evidence: () => Promise<JobEvidence | null> = async () => null,
  ) => {
    const queue = [...statuses];
    return {
      baseUrl: 'http://x', health: vi.fn(), rasters: vi.fn(),
      createJob: vi.fn(async () => queue.shift()!),
      job: vi.fn(async (_id: string) => (queue.length > 1 ? queue.shift()! : queue[0])),
      result: vi.fn(async () => resultText),
      evidence: vi.fn(evidence),
      cancel: vi.fn(async () => {}),
    } satisfies ServiceClient;
  };

  it('reads the evidence after the result, and a failed evidence call leaves the run intact', async () => {
    const request = { flights: {} as never, contract: { project: { name: '', number: '' }, items: [] } };
    const ok = fakeClient([status({}), status({ state: 'done', stage: null })], undefined, async () => EVIDENCE);
    const run = serviceRun(ok, request, { pollMs: 1 });
    await run.result;
    await expect(run.evidence).resolves.toEqual(EVIDENCE);
    expect(ok.evidence).toHaveBeenCalledWith('j20261129-120000-abcd');

    const broken = fakeClient([status({}), status({ state: 'done', stage: null })], undefined, async () => {
      throw new ServiceError('unreachable', 'gone');
    });
    const again = serviceRun(broken, request, { pollMs: 1 });
    await expect(again.result).resolves.toMatchObject({ source: 'job j20261129-120000-abcd' });
    await expect(again.evidence).resolves.toBeNull();

    const failed = serviceRun(fakeClient([status({}), status({ state: 'failed' })]), request, { pollMs: 1 });
    await expect(failed.evidence).resolves.toBeNull();
  });

  it('follows a job to its measurement file', async () => {
    const client = fakeClient([
      status({ state: 'queued', stage: null, queue_position: 1 }),
      status({ stage: 'read', stage_fraction: 0.5 }),
      status({ stage: 'detect', stage_fraction: 0.2 }),
      status({ state: 'done', stage: null }),
    ]);
    const run = serviceRun(client, { flights: {} as never, contract: { project: { name: '', number: '' }, items: [] } }, { pollMs: 1 });
    const updates: RunUpdate[] = [];
    run.subscribe((u) => updates.push(u));
    const set = await run.result;
    expect(set.measurements.length).toBe(parseMeasurementJson(readExample('K158_Aufmass_Beispiel.json'), 'x').measurements.length);
    expect(set.source).toBe('job j20261129-120000-abcd');
    expect(updates.at(-1)!.progress.done).toBe(true);
    expect(updates.some((u) => u.queuePosition === 1)).toBe(true);
    expect(client.result).toHaveBeenCalledWith('j20261129-120000-abcd');
  });

  it('reports a failed job and cancels when stopped', async () => {
    const failed = fakeClient([status({}), status({ state: 'failed', error: { code: 'crs_mismatch', message: 'different CRS' } })]);
    const run = serviceRun(failed, { flights: {} as never, contract: { project: { name: '', number: '' }, items: [] } }, { pollMs: 1 });
    await expect(run.result).rejects.toEqual(new ServiceError('crs_mismatch', 'different CRS'));
    expect(failed.cancel).not.toHaveBeenCalled();

    const slow = fakeClient([status({}), status({ stage: 'detect' })]);
    const stopped = serviceRun(slow, { flights: {} as never, contract: { project: { name: '', number: '' }, items: [] } }, { pollMs: 5 });
    await vi.waitFor(() => expect(slow.job).toHaveBeenCalled());
    stopped.stop();
    await expect(stopped.result).rejects.toMatchObject({ code: 'cancelled' });
    expect(slow.cancel).toHaveBeenCalledWith('j20261129-120000-abcd');
  });

  it('keeps following through a brief loss of the forwarded port', async () => {
    const client = fakeClient([status({}), status({ state: 'done', stage: null })]);
    let drops = 2;
    const job = client.job;
    client.job = vi.fn(async (id: string) => (drops-- > 0 ? Promise.reject(new ServiceError('unreachable', 'gone')) : job(id)));
    const run = serviceRun(client, { flights: {} as never, contract: { project: { name: '', number: '' }, items: [] } }, { pollMs: 1 });
    await expect(run.result).resolves.toMatchObject({ source: 'job j20261129-120000-abcd' });
  });
});

describe('measurement file from the service', () => {
  it('marks results of a simulated pipeline', () => {
    const text = readExample('K158_Aufmass_Beispiel.json');
    const data = { ...JSON.parse(text), processing: { pipeline: 'demo', simulated: true } };
    expect(parseMeasurementJson(JSON.stringify(data), 'x').simulated).toBe(true);
    expect(parseMeasurementJson(text, 'x').simulated).toBeUndefined();
  });
});
