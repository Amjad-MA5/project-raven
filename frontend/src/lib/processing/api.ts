/**
 * Client of the processing service on the GPU machine (processing-api/API.md). The service holds the
 * GeoTIFFs and runs the models; Raven sends a job (the flights by fingerprint and the contract items),
 * follows its progress and reads back the measurement file it already knows.
 */
import type { RasterFile } from '../geotiff.ts';

export const API_VERSION = 1;

export interface ServiceHealth {
  service: string;
  api_version: number;
  version: string;
  pipeline: {
    id: string;
    name: string;
    description: string;
    simulated: boolean;
    stages: string[];
    /** What keeps a job from running, e.g. missing model weights. */
    problems?: string[];
  };
  stages: string[];
  /** GPU name, or "CPU". */
  device: string;
  rasters: number;
  jobs_waiting: number;
  auth_required: boolean;
}

export interface ServiceRaster {
  fingerprint: string;
  file_name: string;
  /** Place under the service's data folder. */
  location: string;
  size_bytes: number;
  /** null when the service cannot read headers (no rasterio there). */
  kind: 'elevation' | 'orthophoto' | null;
  width?: number;
  height?: number;
  bands?: number;
  bits?: number;
  sample_format?: 'uint' | 'int' | 'float';
  compression?: string;
  big_tiff?: boolean;
  georeferenced?: boolean;
  pixel_size_m?: number;
  area_km2?: number;
  crs_name?: string;
  epsg?: number;
  software?: string;
  date?: string;
  /** Two files on the service share this fingerprint; it cannot be used until one is removed. */
  ambiguous?: boolean;
}

export type JobState = 'queued' | 'running' | 'done' | 'failed' | 'cancelled';
export type ServiceStageState = 'waiting' | 'running' | 'done' | 'skipped' | 'failed';

export interface JobStatus {
  id: string;
  state: JobState;
  stage: string | null;
  stage_fraction: number;
  overall: number;
  message: string;
  stages: Record<string, { state: ServiceStageState; fraction: number; message: string }>;
  error: { code: string; message: string } | null;
  queue_position?: number;
}

export interface RasterRef {
  fingerprint: string;
  file_name: string;
  size_bytes: number;
}

export interface JobRequest {
  flights: Record<'previous' | 'current', { date: string; elevation?: RasterRef; orthophoto?: RasterRef }>;
  contract: {
    project: { name: string; number: string };
    items: { oz: string; short_text: string; unit: string; qty: number; atv: string }[];
  };
  options?: Record<string, unknown>;
}

/** One detected object: world bounds, its place along the road axis, and whether it counts in the bill. */
export interface EvidenceBox {
  cls: string;
  score: number;
  /** [left, bottom, right, top] in the evidence's CRS. */
  bbox: [number, number, number, number];
  centre: [number, number];
  /** Metres along and off the road axis; null without an axis. */
  station: number | null;
  offset: number | null;
  /** False when the object is farther from the axis than the item allows: listed, not billed. */
  counted: boolean;
}

/** The objects behind one contract item's count on one flight. */
export interface EvidenceItem {
  oz: string;
  flight: 'previous' | 'current';
  date: string;
  file_name: string;
  /** "dashboard" (the dashboard's background detector) or "scan" (scanned for this job). */
  source: string | null;
  road_map: string | null;
  scale: number | null;
  classes: string[];
  min_score: number;
  max_offset_m: number | null;
  boxes: EvidenceBox[];
}

/** GET /jobs/<id>/evidence: the detected objects behind a finished job's counts. */
export interface JobEvidence {
  crs: string | null;
  axis: boolean;
  section_length_m: number | null;
  /** The last section ends here, as in the bill. */
  axis_length_m: number | null;
  items: EvidenceItem[];
}

export class ServiceError extends Error {
  constructor(
    readonly code: string,
    message: string,
    readonly status = 0,
    readonly details?: unknown,
  ) {
    super(message);
  }
}

export interface ServiceClient {
  readonly baseUrl: string;
  health(): Promise<ServiceHealth>;
  rasters(refresh?: boolean): Promise<ServiceRaster[]>;
  createJob(request: JobRequest): Promise<JobStatus>;
  job(id: string): Promise<JobStatus>;
  /** The measurement file of a finished job, as text for parseMeasurementFile. */
  result(id: string): Promise<string>;
  /** The detected objects behind a finished job's counts; null when the pipeline has none (404). */
  evidence(id: string): Promise<JobEvidence | null>;
  cancel(id: string): Promise<void>;
}

/** "localhost:8100/" to "http://localhost:8100". */
export function normalizeServiceUrl(url: string): string {
  const trimmed = url.trim().replace(/\/+$/, '');
  if (!trimmed) return '';
  return /^https?:\/\//i.test(trimmed) ? trimmed : `http://${trimmed}`;
}

export function serviceClient(
  url: string,
  token = '',
  fetchImpl: typeof fetch = (...args) => fetch(...args),
  timeoutMs = 15000,
): ServiceClient {
  const baseUrl = normalizeServiceUrl(url);

  const call = async (method: string, path: string, body?: unknown): Promise<Response> => {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const headers: Record<string, string> = {};
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    if (token) headers.Authorization = `Bearer ${token}`;
    let response: Response;
    try {
      response = await fetchImpl(`${baseUrl}/api/v1${path}`, {
        method,
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: controller.signal,
      });
    } catch (e) {
      throw controller.signal.aborted
        ? new ServiceError('timeout', `no answer within ${timeoutMs / 1000} s`)
        : new ServiceError('unreachable', e instanceof Error ? e.message : String(e));
    } finally {
      clearTimeout(timer);
    }
    if (!response.ok) {
      let error: { code?: string; message?: string; details?: unknown } = {};
      try {
        error = ((await response.json()) as { error?: typeof error }).error ?? {};
      } catch {
        /* not JSON */
      }
      throw new ServiceError(error.code ?? `http_${response.status}`, error.message ?? response.statusText, response.status, error.details);
    }
    return response;
  };
  const json = async <T,>(method: string, path: string, body?: unknown): Promise<T> => {
    const response = await call(method, path, body);
    try {
      return (await response.json()) as T;
    } catch {
      throw new ServiceError('bad_answer', 'the service sent an answer that is not JSON');
    }
  };

  return {
    baseUrl,
    health: async () => {
      const health = await json<ServiceHealth>('GET', '/health');
      if (health.service !== 'raven-processing') throw new ServiceError('not_raven', 'this address is not a Raven processing service');
      if (health.api_version !== API_VERSION) {
        throw new ServiceError('version', `the service speaks API version ${health.api_version}, Raven ${API_VERSION}`);
      }
      return health;
    },
    rasters: async (refresh = false) => (await json<{ rasters: ServiceRaster[] }>('GET', `/rasters${refresh ? '?refresh=1' : ''}`)).rasters,
    createJob: (request) => json<JobStatus>('POST', '/jobs', request),
    job: (id) => json<JobStatus>('GET', `/jobs/${encodeURIComponent(id)}`),
    result: async (id) => (await call('GET', `/jobs/${encodeURIComponent(id)}/result`)).text(),
    evidence: async (id) => {
      try {
        return await json<JobEvidence>('GET', `/jobs/${encodeURIComponent(id)}/evidence`);
      } catch (e) {
        if (e instanceof ServiceError && e.status === 404) return null; // no evidence, or an older service
        throw e;
      }
    },
    cancel: async (id) => {
      await call('DELETE', `/jobs/${encodeURIComponent(id)}`);
    },
  };
}

/** A GeoTIFF on the service, in the shape Raven shows for a file the user picks. */
export function rasterFromService(r: ServiceRaster): RasterFile | null {
  if (!r.kind) return null;
  return {
    fileName: r.file_name,
    sizeBytes: r.size_bytes,
    kind: r.kind,
    bigTiff: r.big_tiff ?? false,
    width: r.width ?? 0,
    height: r.height ?? 0,
    bands: r.bands ?? 1,
    bits: r.bits ?? 8,
    sampleFormat: r.sample_format ?? 'uint',
    compression: r.compression ?? 'none',
    georeferenced: r.georeferenced ?? false,
    pixelSizeM: r.pixel_size_m ?? 0,
    areaKm2: r.area_km2 ?? 0,
    software: r.software ?? '',
    crsName: r.crs_name ?? '',
    epsg: r.epsg ?? 0,
    date: r.date ?? '',
    fingerprint: r.fingerprint,
    location: r.location,
  };
}
