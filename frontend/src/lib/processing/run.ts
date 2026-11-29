/**
 * A processing run as the processing view follows it: the simulated demo, or a job on the processing
 * service. A run starts when the user clicks, not when a view mounts, so a job is created once.
 */
import { parseMeasurementJson } from '../measurements.ts';
import { COMPLETE, simulateProcessing, STAGES, type Progress, type StageId } from '../pipeline.ts';
import type { MeasurementSet } from '../types.ts';
import { ServiceError, type JobEvidence, type JobRequest, type JobStatus, type ServiceClient } from './api.ts';

export interface RunUpdate {
  progress: Progress;
  /** The service's own words per stage, e.g. "tile 120 of 284" or why a stage was skipped. */
  messages: Partial<Record<StageId, string>>;
  /** Stages the service does not do yet; their results are not shown as measured. */
  skipped: StageId[];
  /** Place in the service's queue while other jobs run first. */
  queuePosition?: number;
}

export interface Run {
  kind: 'demo' | 'service';
  /** Calls the listener with the latest update at once, then with every new one. */
  subscribe(listener: (update: RunUpdate) => void): () => void;
  result: Promise<MeasurementSet>;
  /** The detected objects behind the counts, after the result; null when there are none. Never rejects. */
  evidence: Promise<JobEvidence | null>;
  /** Stops following; a service job is cancelled. */
  stop(): void;
  /** Demo only: jump to the end. */
  skip?(): void;
}

const START: RunUpdate = { progress: { stage: 0, fraction: 0, overall: 0, done: false }, messages: {}, skipped: [] };

function hub() {
  let latest = START;
  const listeners = new Set<(u: RunUpdate) => void>();
  return {
    emit(update: RunUpdate) {
      latest = update;
      listeners.forEach((l) => l(update));
    },
    subscribe(listener: (u: RunUpdate) => void) {
      listeners.add(listener);
      listener(latest);
      return () => void listeners.delete(listener);
    },
  };
}

/** The simulated steps over the measurements already loaded. */
export function demoRun(set: MeasurementSet, speed = 1): Run {
  const h = hub();
  const stop = simulateProcessing((progress) => h.emit({ progress, messages: {}, skipped: [] }), speed);
  return {
    kind: 'demo',
    subscribe: h.subscribe,
    result: Promise.resolve(set),
    evidence: Promise.resolve(null),
    stop,
    skip: () => {
      stop();
      h.emit({ progress: COMPLETE, messages: {}, skipped: [] });
    },
  };
}

const isStage = (s: string | null): s is StageId => s !== null && (STAGES as readonly string[]).includes(s);

/** Raven's view of a job's status; the last stage, "check", is Raven's own and follows the result. */
export function updateFromStatus(status: JobStatus): RunUpdate {
  const messages: Partial<Record<StageId, string>> = {};
  const skipped: StageId[] = [];
  for (const [id, s] of Object.entries(status.stages ?? {})) {
    if (!isStage(id)) continue;
    if (s.message) messages[id] = s.message;
    if (s.state === 'skipped') skipped.push(id);
  }
  const check = STAGES.indexOf('check');
  const stage = status.state === 'done' ? check : isStage(status.stage) ? STAGES.indexOf(status.stage) : 0;
  const fraction = status.state === 'done' ? 0 : Math.min(1, Math.max(0, status.stage_fraction ?? 0));
  return {
    progress: { stage, fraction, overall: (stage + fraction) / STAGES.length, done: false },
    messages,
    skipped,
    queuePosition: status.state === 'queued' ? status.queue_position : undefined,
  };
}

export interface ServiceRunOptions {
  pollMs?: number;
  /** Consecutive failed polls tolerated (a forwarded port can drop for a moment). */
  retries?: number;
}

/** Starts a job on the service and follows it until its measurement file is read. */
export function serviceRun(client: ServiceClient, request: JobRequest, options: ServiceRunOptions = {}): Run {
  const { pollMs = 1000, retries = 5 } = options;
  const h = hub();
  let stopped = false;
  let jobId: string | null = null;
  let final = false;
  let wake: (() => void) | null = null;
  const sleep = (ms: number) =>
    new Promise<void>((resolve) => {
      const timer = setTimeout(resolve, ms);
      wake = () => {
        clearTimeout(timer);
        resolve();
      };
    });

  const follow = async (): Promise<MeasurementSet> => {
    let status = await client.createJob(request);
    jobId = status.id;
    if (stopped) void client.cancel(status.id).catch(() => {}); // stopped while the job was being created
    let failures = 0;
    for (;;) {
      if (stopped) throw new ServiceError('cancelled', 'cancelled');
      h.emit(updateFromStatus(status));
      if (status.state === 'done') break;
      if (status.state === 'failed') {
        final = true;
        throw new ServiceError(status.error?.code ?? 'failed', status.error?.message ?? 'the job failed');
      }
      if (status.state === 'cancelled') {
        final = true;
        throw new ServiceError('cancelled', 'the job was cancelled on the service');
      }
      await sleep(pollMs);
      if (stopped) throw new ServiceError('cancelled', 'cancelled');
      try {
        status = await client.job(status.id);
        failures = 0;
      } catch (e) {
        if (!(e instanceof ServiceError) || !['unreachable', 'timeout'].includes(e.code) || ++failures > retries) throw e;
      }
    }
    final = true;
    const set = parseMeasurementJson(await client.result(status.id), `job ${status.id}`);
    h.emit({ ...updateFromStatus(status), progress: COMPLETE });
    return set;
  };

  const result = follow();
  result.catch(() => {}); // the processing view reports failures; keep them off the console
  // Extra detail for the Detections tab: a missing or failed answer leaves the bill as it is.
  const evidence = result.then(
    () => (jobId ? client.evidence(jobId).catch(() => null) : null),
    () => null,
  );
  return {
    kind: 'service',
    subscribe: h.subscribe,
    result,
    evidence,
    stop: () => {
      if (stopped) return;
      stopped = true;
      wake?.();
      if (jobId && !final) void client.cancel(jobId).catch(() => {});
    },
  };
}
