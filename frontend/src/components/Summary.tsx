import { CircleCheck, TriangleAlert } from 'lucide-react';
import type { Format } from '../format.ts';
import { useI18n } from '../i18n.ts';
import type { BillingSummary } from '../lib/billing.ts';
import { ALIGNMENT_NOISE_LIMIT_M, ALIGNMENT_OFFSET_LIMIT_M, COVERAGE_LIMIT_PCT } from '../lib/risks.ts';
import type { MeasurementSet, Risk } from '../lib/types.ts';
import { SeverityIcon } from './RiskBits.tsx';
import { Term } from './Term.tsx';

interface Props {
  summary: BillingSummary;
  set: MeasurementSet;
  risks: Risk[];
  contractValueCents: number;
  fmt: Format;
}

export function Summary({ summary, set, risks, contractValueCents, fmt }: Props) {
  const { t } = useI18n();
  const { totals } = summary;
  const critical = risks.filter((r) => r.severity === 'critical').length;
  const warning = risks.filter((r) => r.severity === 'warning').length;
  const q = set.quality ?? {};
  const alignmentOk =
    Math.abs(q.alignmentOffsetM ?? 0) <= ALIGNMENT_OFFSET_LIMIT_M && (q.alignmentNoiseM ?? 0) <= ALIGNMENT_NOISE_LIMIT_M;
  const coverageOk = (q.coveragePct ?? 100) >= COVERAGE_LIMIT_PCT;
  const share = contractValueCents > 0 ? totals.cumulativeCents / contractValueCents : 0;

  return (
    <>
      <section className="kpis stagger" aria-label={t('summary')}>
        <div className="kpi">
          <div className="kpi-label"><Term text={t('kpiPeriod')} /></div>
          <div className="kpi-value">{fmt.money(totals.periodCents)}</div>
          <div className="kpi-sub">{t('kpiPeriodSub', { previous: fmt.date(set.flights.previous) })}</div>
        </div>
        <div className="kpi">
          <div className="kpi-label"><Term text={t('kpiTotal')} /></div>
          <div className="kpi-value">{fmt.money(totals.cumulativeCents)}</div>
          <div className="kpi-sub">{t('kpiTotalSub', { share: fmt.percent(share) })}</div>
        </div>
        <div className="kpi">
          <div className="kpi-label"><Term text={t('kpiItems')} /></div>
          <div className="kpi-value">
            {totals.itemsBilled} <span className="muted">/ {summary.items.length + summary.unmatched.length}</span>
          </div>
          <div className="kpi-sub">
            {t('kpiItemsSub', { rows: totals.rowsIncluded, all: totals.rowsIncluded + totals.rowsExcluded })}
          </div>
        </div>
        <div className="kpi kpi-risk">
          <div className="kpi-label">{t('kpiRisks')}</div>
          <div className="kpi-value">
            {critical + warning}
            {critical > 0 && (
              <span className="pill pill-critical">
                <SeverityIcon severity="critical" size={12} /> {critical}
              </span>
            )}
          </div>
          <div className="kpi-sub">{t('kpiRisksSub', { critical, warning })}</div>
        </div>
      </section>
      {(q.alignmentOffsetM !== undefined || q.coveragePct !== undefined) && (
        <div className="quality">
          {q.alignmentOffsetM !== undefined && (
            <span className={`pill ${alignmentOk ? 'pill-ok' : 'pill-warning'}`}>
              {alignmentOk ? <CircleCheck size={13} aria-hidden /> : <TriangleAlert size={13} aria-hidden />}
              {t('alignment', { offset: fmt.num((q.alignmentOffsetM ?? 0) * 100, 1), noise: fmt.num((q.alignmentNoiseM ?? 0) * 100, 1) })}
            </span>
          )}
          {q.coveragePct !== undefined && (
            <span className={`pill ${coverageOk ? 'pill-ok' : 'pill-warning'}`}>
              {coverageOk ? <CircleCheck size={13} aria-hidden /> : <TriangleAlert size={13} aria-hidden />}
              {t('coverage', { pct: fmt.num(q.coveragePct, 1) })}
            </span>
          )}
        </div>
      )}
    </>
  );
}
