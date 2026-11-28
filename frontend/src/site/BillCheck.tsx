import { CircleAlert, CircleCheck, CircleHelp } from 'lucide-react';
import type { Format } from '../format.ts';
import { useI18n } from '../i18n.ts';
import { ALIGNMENT_NOISE_LIMIT_M, ALIGNMENT_OFFSET_LIMIT_M, COVERAGE_LIMIT_PCT } from '../lib/risks.ts';
import type { PairQuality } from './bundle.ts';
import { verdict } from './grid.ts';

/** "Can we bill this?": the flight pair's alignment against Raven's limits, and the ± the offset adds to volumes. */
export function BillCheck({ q, countedM2, fmt }: { q?: PairQuality; countedM2: number; fmt: Format }) {
  const { t } = useI18n();
  const v = verdict(q);
  const Icon = v.level === 'ok' ? CircleCheck : v.level === 'warn' ? CircleAlert : CircleHelp;
  const reason = (r: (typeof v.reasons)[number]) =>
    r === 'offset'
      ? t('reason_offset', { v: fmt.num(Math.abs(q!.biasM) * 100, 1), lim: fmt.num(ALIGNMENT_OFFSET_LIMIT_M * 100, 0) })
      : r === 'spread'
        ? t('reason_spread', { v: fmt.num(q!.nmadM * 100, 1), lim: fmt.num(ALIGNMENT_NOISE_LIMIT_M * 100, 0) })
        : t('reason_coverage', { v: fmt.num(q!.coveragePct, 1), lim: fmt.num(COVERAGE_LIMIT_PCT, 0) });
  return (
    <section className={`billcheck is-${v.level}`} aria-live="polite">
      <h3>
        <Icon size={18} aria-hidden /> {t('billTitle')}
      </h3>
      <p className="billcheck-verdict">{t(v.level === 'ok' ? 'billOk' : v.level === 'warn' ? 'billWarn' : 'billNone')}</p>
      {v.reasons.length > 0 && (
        <ul>
          {v.reasons.map((r) => (
            <li key={r}>{reason(r)}</li>
          ))}
        </ul>
      )}
      {q && <p className="sub">{t('billPlusMinus', { v: fmt.num(Math.abs(q.biasM) * countedM2, 0) })}</p>}
    </section>
  );
}
