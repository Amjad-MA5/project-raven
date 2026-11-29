import { ArrowLeft, ArrowRight, Circle, CircleCheck, CircleDashed, FastForward, LoaderCircle, TriangleAlert, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { Format } from '../format.ts';
import { RavenMark } from '../brand.tsx';
import { useI18n } from '../i18n.ts';
import { STAGES, type StageResults } from '../lib/pipeline.ts';
import type { Run, RunUpdate } from '../lib/processing/run.ts';
import type { MeasurementSet } from '../lib/types.ts';
import { PipelineVisual } from './PipelineVisual.tsx';
import { Term } from './Term.tsx';

interface Props {
  run: Run;
  /** The step results the bill is built on, once the measurements are there. */
  resultsFor: (set: MeasurementSet) => StageResults | null;
  /** Who measures: the demo note, or the service's pipeline and machine. */
  note: string;
  fmt: Format;
  onShowBill: () => void;
  /** Leaves the view; a running job is cancelled by the caller. */
  onBack: () => void;
}

const START: RunUpdate = { progress: { stage: 0, fraction: 0, overall: 0, done: false }, messages: {}, skipped: [] };

export function ProcessingView({ run, resultsFor, note, fmt, onShowBill, onBack }: Props) {
  const { t } = useI18n();
  const [update, setUpdate] = useState<RunUpdate>(START);
  const [set, setSet] = useState<MeasurementSet | null>(null);
  const [error, setError] = useState<{ code?: string; message: string } | null>(null);
  const showBillButton = useRef<HTMLButtonElement>(null);

  useEffect(() => run.subscribe(setUpdate), [run]);
  useEffect(() => {
    let live = true;
    run.result.then(
      (s) => live && setSet(s),
      (e: { code?: string; message?: string }) => live && setError({ code: e.code, message: e.message ?? String(e) }),
    );
    return () => {
      live = false;
    };
  }, [run]);

  const { progress } = update;
  const complete = progress.done && set !== null;
  const results = useMemo(() => (set ? resultsFor(set) : null), [set, resultsFor]);

  useEffect(() => {
    if (complete) showBillButton.current?.focus();
  }, [complete]);

  const format = (key: string, value: string | number): string => {
    if (typeof value !== 'number') return value;
    if (key === 'from' || key === 'to') return fmt.station(value);
    if (key === 'gb' || key === 'offset' || key === 'noise' || key === 'pct') return fmt.num(value, 1);
    return fmt.num(value, 0);
  };
  const resultText = (id: (typeof STAGES)[number]) => {
    const r = results?.[id];
    if (!r) return update.messages[id] ?? t('statusDone');
    const params = Object.fromEntries(Object.entries(r.params).map(([k, v]) => [k, format(k, v)]));
    return t(r.key as 'resRead', params);
  };

  const current = Math.min(progress.stage, STAGES.length - 1);
  const visualStage = complete ? STAGES.length - 1 : current;
  const failed = error !== null && error.code !== 'cancelled';

  return (
    <section className="processing enter">
      <div className="processing-head">
        <h1>
          {complete && <RavenMark size={44} className="swap" />}
          {complete ? t('processingDone') : t('processingTitle')}
        </h1>
        {complete && <p className="brand-line enter">{t('brandLine')}</p>}
        <p className="muted simulated">{note}</p>
        <div className="overall">
          <div className="overall-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress.overall * 100)}>
            <span style={{ transform: `scaleX(${complete ? 1 : progress.overall})` }} />
          </div>
          <span className="overall-text">
            {complete
              ? t('statusDone')
              : update.queuePosition
                ? t('queued', { n: update.queuePosition })
                : t('stepOf', { n: current + 1, total: STAGES.length })}{' '}
            · {Math.round((complete ? 1 : progress.overall) * 100)} %
          </span>
        </div>
      </div>

      {failed && (
        <div className="notice notice-warning" role="alert">
          <TriangleAlert size={15} aria-hidden />
          <p>{t('jobFailed', { message: error.message })}</p>
        </div>
      )}

      <div className="processing-body">
        <ol className="steps" aria-live="polite">
          {STAGES.map((id, i) => {
            const skipped = update.skipped.includes(id);
            const state = complete || i < progress.stage ? (skipped ? 'skipped' : 'done')
              : i === progress.stage ? (failed ? 'failed' : 'running') : 'waiting';
            const elements = results?.[id].elements;
            const label = { done: 'statusDone', skipped: 'statusSkipped', running: 'statusRunning', failed: 'statusFailed', waiting: 'statusWaiting' }[state];
            return (
              <li key={id} className={`step step-${state}`}>
                <span className="step-icon" aria-label={t(label as 'statusDone')}>
                  {state === 'done' ? <CircleCheck size={20} />
                    : state === 'skipped' ? <CircleDashed size={20} />
                      : state === 'running' ? <LoaderCircle size={20} className="spin" />
                        : state === 'failed' ? <TriangleAlert size={20} /> : <Circle size={20} />}
                </span>
                <div className="step-body">
                  <span className="step-title">{t(`stage_${id}` as 'stage_read')}</span>
                  {state !== 'waiting' && (
                    <span className="step-norm">
                      <Term text={t('normLabel')} />: {t(`stage_${id}_norm` as 'stage_read_norm')}
                    </span>
                  )}
                  {(state === 'running' || state === 'failed') && (
                    <>
                      <span className="step-desc">{t(`stage_${id}_desc` as 'stage_read_desc')}</span>
                      {update.messages[id] && run.kind === 'service' && <span className="step-message">{update.messages[id]}</span>}
                      <span className="step-bar"><span style={{ transform: `scaleX(${progress.fraction})` }} /></span>
                    </>
                  )}
                  {state === 'skipped' && (
                    <span className="step-result step-skipped">
                      {update.messages[id] ? t('stageSkipped', { reason: update.messages[id]! }) : t('stageSkippedPlain')}
                    </span>
                  )}
                  {state === 'done' && (
                    <span className="step-result">
                      {resultText(id)}
                      {elements && elements.length > 0 && (
                        <span className="found stagger">
                          {elements.map((e) => (
                            <span key={e.oz} className="pill pill-neutral">
                              <strong>{fmt.qty(e.total, e.unit)} {e.unit}</strong> {e.text}
                            </span>
                          ))}
                        </span>
                      )}
                    </span>
                  )}
                </div>
              </li>
            );
          })}
        </ol>

        <div className="card visual">
          <PipelineVisual stage={complete ? STAGES.length : progress.stage} fraction={progress.fraction} />
          <p className="caption">
            <strong>{t('whatYouSee')}:</strong> {t(`stage_${STAGES[visualStage]}_see` as 'stage_read_see')}
          </p>
        </div>
      </div>

      <div className="actions processing-actions">
        {complete ? (
          <button ref={showBillButton} type="button" className="btn btn-primary btn-large" onClick={onShowBill}>
            {t('showBill')} <ArrowRight size={18} aria-hidden />
          </button>
        ) : error ? (
          <button type="button" className="btn" onClick={onBack}>
            <ArrowLeft size={15} aria-hidden /> {t('backToImport')}
          </button>
        ) : run.skip ? (
          <button type="button" className="btn" onClick={run.skip}>
            <FastForward size={15} aria-hidden /> {t('skip')}
          </button>
        ) : (
          <button type="button" className="btn" onClick={onBack}>
            <X size={15} aria-hidden /> {t('cancelRun')}
          </button>
        )}
      </div>
    </section>
  );
}
