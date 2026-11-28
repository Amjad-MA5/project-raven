import { ArrowRight, Circle, CircleCheck, FastForward, LoaderCircle } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { Format } from '../format.ts';
import { RavenMark } from '../brand.tsx';
import { useI18n } from '../i18n.ts';
import type { SitePreview } from '../lib/backend.ts';
import { COMPLETE, simulateProcessing, STAGES, type Progress, type StageResults } from '../lib/pipeline.ts';
import { LivePreview } from './LivePreview.tsx';
import { PipelineVisual } from './PipelineVisual.tsx';

interface Props {
  results: StageResults;
  fmt: Format;
  onShowBill: () => void;
  /** Real processing; without it the steps are simulated. Returns a function that stops the run. */
  run?: (onProgress: (p: Progress) => void) => () => void;
  /** Real processing failed and the steps fell back to the simulation (the reason is in the page banner). */
  fellBack?: boolean;
  /** `run` processes on Raven's local server rather than in the browser. */
  server?: boolean;
  /** The server's latest live view of the site; shown in place of the illustration. */
  preview?: SitePreview;
}

const START: Progress = { stage: 0, fraction: 0, overall: 0, done: false };

export function ProcessingView({ results, fmt, onShowBill, run, fellBack, server, preview }: Props) {
  const { t } = useI18n();
  const [progress, setProgress] = useState<Progress>(START);
  const stop = useRef<() => void>(() => {});
  const showBillButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    stop.current = (run ?? simulateProcessing)(setProgress);
    return () => stop.current();
  }, []);

  useEffect(() => {
    if (progress.done) showBillButton.current?.focus();
  }, [progress.done]);

  const skip = () => {
    stop.current();
    setProgress(COMPLETE);
  };

  const format = (key: string, value: string | number): string => {
    if (typeof value !== 'number') return value;
    if (key === 'from' || key === 'to') return fmt.station(value);
    if (key === 'gb' || key === 'offset' || key === 'noise' || key === 'pct') return fmt.num(value, 1);
    return fmt.num(value, 0);
  };
  const resultText = (id: (typeof STAGES)[number]) => {
    const r = results[id];
    const params = Object.fromEntries(Object.entries(r.params).map(([k, v]) => [k, format(k, v)]));
    return t(r.key as 'resRead', params);
  };

  const current = Math.min(progress.stage, STAGES.length - 1);
  const visualStage = progress.done ? STAGES.length - 1 : progress.stage;

  return (
    <section className="processing enter">
      <div className="processing-head">
        <h1>
          {progress.done && <RavenMark size={44} className="swap" />}
          {progress.done ? t('processingDone') : t('processingTitle')}
        </h1>
        {progress.done && <p className="brand-line enter">{t('brandLine')}</p>}
        <p className="muted simulated">{run && !fellBack ? t(server ? 'serverNote' : 'browserNote') : t('simulatedNote')}</p>
        <div className="overall">
          <div className="overall-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress.overall * 100)}>
            <span style={{ transform: `scaleX(${progress.overall})` }} />
          </div>
          <span className="overall-text">
            {progress.done ? t('statusDone') : t('stepOf', { n: current + 1, total: STAGES.length })} · {Math.round(progress.overall * 100)} %
          </span>
        </div>
      </div>

      <div className="processing-body">
        <ol className="steps" aria-live="polite">
          {STAGES.map((id, i) => {
            const state = i < progress.stage || progress.done ? 'done' : i === progress.stage ? 'running' : 'waiting';
            const elements = results[id].elements;
            return (
              <li key={id} className={`step step-${state}`}>
                <span className="step-icon" aria-label={t(state === 'done' ? 'statusDone' : state === 'running' ? 'statusRunning' : 'statusWaiting')}>
                  {state === 'done' ? <CircleCheck size={20} /> : state === 'running' ? <LoaderCircle size={20} className="spin" /> : <Circle size={20} />}
                </span>
                <div className="step-body">
                  <span className="step-title">{t(`stage_${id}` as 'stage_read')}</span>
                  {state === 'running' && (
                    <>
                      <span className="step-desc">{t(`stage_${id}_desc` as 'stage_read_desc')}</span>
                      <span className="step-bar"><span style={{ transform: `scaleX(${progress.fraction})` }} /></span>
                    </>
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
          {preview ? (
            <>
              <LivePreview preview={preview} stage={progress.done ? STAGES.length : progress.stage} fraction={progress.fraction} />
              <p className="caption">
                <strong>
                  {t('liveSource')}
                  {preview.flight && <> · {t('liveFlight', { date: preview.flight })}</>}:
                </strong>{' '}
                {t('liveSee')}
              </p>
            </>
          ) : (
            <>
              <PipelineVisual stage={progress.done ? STAGES.length : progress.stage} fraction={progress.fraction} />
              <p className="caption">
                <strong>{t('whatYouSee')}:</strong> {t(`stage_${STAGES[visualStage]}_see` as 'stage_read_see')}
              </p>
            </>
          )}
        </div>
      </div>

      <div className="actions processing-actions">
        {progress.done ? (
          <button ref={showBillButton} type="button" className="btn btn-primary btn-large" onClick={onShowBill}>
            {t('showBill')} <ArrowRight size={18} aria-hidden />
          </button>
        ) : run && !fellBack ? null : (
          <button type="button" className="btn" onClick={skip}>
            <FastForward size={15} aria-hidden /> {t('skip')}
          </button>
        )}
      </div>
    </section>
  );
}
