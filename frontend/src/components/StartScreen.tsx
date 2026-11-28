import { FileCheck2, ScanLine, Sparkles } from 'lucide-react';
import { useEffect, useState } from 'react';
import { RavenMark } from '../brand.tsx';
import { useI18n } from '../i18n.ts';
import { COMPLETE, simulateProcessing, STAGES, type Progress } from '../lib/pipeline.ts';
import { PipelineVisual } from './PipelineVisual.tsx';

interface Props {
  onImport: () => void;
  onExample: () => void;
}

/** The illustration plays every step once, quickly, when the page opens: a first impression of the work. */
const INTRO_SPEED = 9;

export function StartScreen({ onImport, onExample }: Props) {
  const { t } = useI18n();
  const [intro, setIntro] = useState<Progress>({ stage: 0, fraction: 0, overall: 0, done: false });

  useEffect(() => {
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      setIntro(COMPLETE);
      return;
    }
    return simulateProcessing(setIntro, INTRO_SPEED);
  }, []);

  const steps = [
    { icon: <ScanLine size={22} aria-hidden />, title: t('startStep1'), desc: t('startStep1Desc') },
    { icon: <Sparkles size={22} aria-hidden />, title: t('startStep2'), desc: t('startStep2Desc') },
    { icon: <FileCheck2 size={22} aria-hidden />, title: t('startStep3'), desc: t('startStep3Desc') },
  ];
  return (
    <section className="start">
      <div className="start-hero">
        <div className="start-copy stagger">
          <span className="eyebrow">
            <RavenMark size={26} /> <span className="sheen-text">{t('startEyebrow')}</span>
          </span>
          <h1 className="start-title">{t('startTitle')}</h1>
          <p className="brand-line">{t('brandLine')}</p>
          <p className="lead">{t('startLead')}</p>
          <div className="actions">
            <button type="button" className="btn btn-primary btn-large" onClick={onImport}>
              <ScanLine size={18} aria-hidden /> {t('importPointClouds')}
            </button>
            <button type="button" className="link" onClick={onExample}>
              {t('openExampleBill')}
            </button>
          </div>
        </div>
        <div className="card start-visual enter" aria-hidden>
          <PipelineVisual stage={intro.done ? STAGES.length : intro.stage} fraction={intro.fraction} />
        </div>
      </div>
      <ol className="start-steps stagger">
        {steps.map((s, i) => (
          <li key={s.title}>
            <span className="start-icon">{s.icon}</span>
            <span className="start-num">{i + 1}</span>
            <strong>{s.title}</strong>
            <span>{s.desc}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}
