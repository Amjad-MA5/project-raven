import { Info, OctagonAlert, TriangleAlert } from 'lucide-react';
import type { Format } from '../format.ts';
import type { Translator } from '../i18n.ts';
import type { Risk, Severity } from '../lib/types.ts';

export function SeverityIcon({ severity, size = 14 }: { severity: Severity; size?: number }) {
  const props = { size, 'aria-hidden': true } as const;
  if (severity === 'critical') return <OctagonAlert {...props} />;
  if (severity === 'warning') return <TriangleAlert {...props} />;
  return <Info {...props} />;
}

/** Small counts per severity, e.g. on an item row. */
export function RiskCounts({ risks, i18n }: { risks: Risk[]; i18n: Translator }) {
  const counts: [Severity, number][] = (['critical', 'warning', 'info'] as Severity[])
    .map((s) => [s, risks.filter((r) => r.severity === s).length] as [Severity, number])
    .filter(([, n]) => n > 0);
  if (!counts.length) return null;
  const titles = [...new Set(risks.map((r) => i18n.risk(r.code).title))].join(' · ');
  return (
    <span className="risk-dots" title={titles}>
      {counts.map(([s, n]) => (
        <span key={s} className={`pill pill-${s}`}>
          <SeverityIcon severity={s} size={12} />
          {n}
          <span className="sr-only">{i18n.severity(s)}</span>
        </span>
      ))}
    </span>
  );
}

/** Risk parameters in the reader's number format; stations as km+m. */
export function riskParams(risk: Risk, fmt: Format): Record<string, string> {
  const unit = String(risk.params.unit ?? '');
  const out: Record<string, string> = { oz: risk.oz ?? '' };
  for (const [key, value] of Object.entries(risk.params)) {
    if (typeof value !== 'number') out[key] = value;
    else if (key === 'from' || key === 'to') out[key] = fmt.station(value);
    else if (key === 'pct' || key.endsWith('Cm')) out[key] = fmt.num(value, 1);
    else if (key === 'value') out[key] = fmt.num(value, 3); // a count with a fraction, shown as it came
    else out[key] = fmt.qty(value, unit);
  }
  return out;
}

/** What a risk does to the bill by default. */
export function riskEffect(risk: Risk): 'excluded' | 'review' | 'none' {
  if (risk.severity === 'critical' || risk.code === 'pipeline_check') return 'excluded';
  return risk.severity === 'warning' ? 'review' : 'none';
}
