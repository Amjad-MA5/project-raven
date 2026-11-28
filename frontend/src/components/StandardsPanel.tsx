import { CircleCheck, Info, TriangleAlert } from 'lucide-react';
import { useI18n, type Key } from '../i18n.ts';
import type { BillingSummary } from '../lib/billing.ts';
import { LAYERS, standardsInBill, type StandardInBill } from '../lib/norms.ts';
import { CHECKS } from '../lib/report.ts';
import { Term } from './Term.tsx';

interface Props {
  summary: BillingSummary;
}

/**
 * The rules the bill is made by: the ATV (VOB/C) of every contract item with its billing rule,
 * the standard each processing step follows, and what Raven cannot settle on its own.
 */
export function StandardsPanel({ summary }: Props) {
  const { t } = useI18n();
  const standards = standardsInBill(summary.items);

  const rowState = (st: StandardInBill) => {
    const { same, other, none } = st.rows;
    if (other > 0) return { kind: 'warning', text: t('std_rowsOther', { n: other }) } as const;
    if (none > 0) return { kind: 'neutral', text: t('std_rowsNone', { n: none }) } as const;
    return { kind: 'ok', text: t('std_rowsSame', { n: same }) } as const;
  };

  return (
    <div className="standards">
      <section className="card">
        <h3><Term text={t('std_title')} /></h3>
        <p className="standards-lead">{t('std_lead')}</p>
        <ul className="atv-list">
          <li className="atv">
            <div className="atv-head">
              <span className="atv-code">DIN 18299</span>
              <span className="atv-title"><Term text={t('atv_18299')} /></span>
            </div>
            <p className="atv-rule">{t('atv_18299_rule')}</p>
            <p className="atv-meta">{t('std_general')}</p>
          </li>
          {standards
            .filter((st) => st.code !== '18299')
            .map((st) => {
              const state = rowState(st);
              return (
                <li key={st.code} className="atv">
                  <div className="atv-head">
                    <span className="atv-code">DIN {st.code}</span>
                    {st.known && <span className="atv-title"><Term text={t(`atv_${st.code}` as Key)} /></span>}
                  </div>
                  <p className="atv-rule">{st.known ? t(`atv_${st.code}_rule` as Key) : t('std_ruleUnknown')}</p>
                  <dl className="atv-meta">
                    <dt><Term text={t('std_items')} /></dt>
                    <dd>
                      {st.items.map((s) => (
                        <span key={s.oz} className="atv-item">
                          <span className="mono">{s.oz}</span> {s.item?.shortText}
                        </span>
                      ))}
                    </dd>
                    {st.methods.length > 0 && (
                      <>
                        <dt><Term text={t('colMethod')} /></dt>
                        <dd>{st.methods.join(' · ')}</dd>
                      </>
                    )}
                  </dl>
                  <span className={`pill pill-${state.kind}`}>
                    {state.kind === 'ok' ? <CircleCheck size={13} aria-hidden /> : state.kind === 'warning' ? <TriangleAlert size={13} aria-hidden /> : <Info size={13} aria-hidden />}
                    {state.text}
                  </span>
                </li>
              );
            })}
        </ul>
      </section>

      <div className="stack">
        <section className="card">
          <h3><Term text={t('layers_title')} /></h3>
          <ol className="layers">
            {LAYERS.map((id) => (
              <li key={id} className="layer">
                <span className="layer-name"><Term text={t(`layer_${id}` as Key)} /></span>
                <span className="layer-norm">{t(`layer_${id}_norm` as Key)}</span>
                <span className="layer-does">{t(`layer_${id}_does` as Key, { n: CHECKS.length })}</span>
              </li>
            ))}
          </ol>
        </section>
        <section className="card">
          <h3><Term text={t('limits_title')} /></h3>
          <ul className="limits">
            {([1, 2, 3, 4, 5, 6] as const).map((n) => (
              <li key={n}>{t(`limit_${n}` as Key)}</li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}
