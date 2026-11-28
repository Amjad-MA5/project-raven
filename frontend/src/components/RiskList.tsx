import { useState } from 'react';
import type { Format } from '../format.ts';
import { useI18n } from '../i18n.ts';
import type { ContractItem, Risk, Severity } from '../lib/types.ts';
import { riskEffect, riskParams, SeverityIcon } from './RiskBits.tsx';
import { Term } from './Term.tsx';

interface Props {
  risks: Risk[];
  items: Map<string, ContractItem>;
  fmt: Format;
  onShow: (risk: Risk) => void;
}

type Filter = 'all' | Severity;

export function RiskList({ risks, items, fmt, onShow }: Props) {
  const i18n = useI18n();
  const { t } = i18n;
  const [filter, setFilter] = useState<Filter>('all');
  const count = (s: Filter) => (s === 'all' ? risks.length : risks.filter((r) => r.severity === s).length);
  const shown = filter === 'all' ? risks : risks.filter((r) => r.severity === filter);
  const effectText = { excluded: t('effectExcluded'), review: t('effectReview'), none: t('effectNone') };

  return (
    <div>
      <div className="filters">
        <div className="segmented" role="group">
          {(['all', 'critical', 'warning', 'info'] as Filter[]).map((f) => (
            <button key={f} type="button" aria-pressed={filter === f} onClick={() => setFilter(f)}>
              {f === 'all' ? t('filterAll') : i18n.severity(f)} ({count(f)})
            </button>
          ))}
        </div>
      </div>
      {shown.length === 0 ? (
        <div className="empty">{t('noRisks')}</div>
      ) : (
        <div className="risk-list">
          {shown.map((risk) => {
            const text = i18n.risk(risk.code, riskParams(risk, fmt));
            const item = risk.oz ? items.get(risk.oz) : undefined;
            return (
              <article key={risk.id} className="risk">
                <div className={`risk-stripe-${risk.severity}`} />
                <div className="risk-body">
                  <div className="risk-head">
                    <span className={`pill pill-${risk.severity}`}>
                      <SeverityIcon severity={risk.severity} size={12} /> {i18n.severity(risk.severity)}
                    </span>
                    <span className="risk-title"><Term text={text.title} /></span>
                    {risk.oz && (
                      <span className="muted">
                        <span className="mono">{risk.oz}</span>
                        {item && ` · ${item.shortText}`}
                      </span>
                    )}
                  </div>
                  <p className="risk-detail">{text.detail}</p>
                  <p className="risk-action">{text.action}</p>
                  <div className="risk-foot">
                    <span>{effectText[riskEffect(risk)]}</span>
                    <span>{risk.measurementIds.length ? t('affects', { n: risk.measurementIds.length }) : t('wholeFlight')}</span>
                    {risk.oz && (
                      <button type="button" className="link" onClick={() => onShow(risk)}>
                        {t('showInTable')}
                      </button>
                    )}
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
