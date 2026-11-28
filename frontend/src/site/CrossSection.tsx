import { useI18n } from '../i18n.ts';
import type { profile } from './grid.ts';
import './crosssection.css';

/** Station in metres as "km+mmm", e.g. 1234 -> "1+234". */
export function formatStation(m: number): string {
  const r = Math.round(m);
  return `${Math.floor(r / 1000)}+${String(r % 1000).padStart(3, '0')}`;
}

/** Tick values on a 0.5 / 1 / 2 / 5 (x10^k) step covering [lo, hi], about `target` ticks. */
export function niceTicks(lo: number, hi: number, target = 5): number[] {
  const raw = (hi - lo) / target;
  if (!(raw > 0)) return [lo];
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [0.5, 1, 2, 5, 10].map((k) => k * mag).find((s) => s >= raw) ?? 10 * mag;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step - 1e-9); v * step <= hi + 1e-9; v++) out.push(Math.round(v * step * 1e6) / 1e6 + 0);
  return out;
}

/** Runs of consecutive finite values as [index, value] points; gaps (NaN) start a new run. */
export function segments(values: number[]): [number, number][][] {
  const runs: [number, number][][] = [];
  let cur: [number, number][] | null = null;
  values.forEach((v, i) => {
    if (Number.isFinite(v)) (cur ??= (runs.push([]), runs[runs.length - 1])).push([i, v]);
    else cur = null;
  });
  return runs;
}

const W = 640;
const H = 260;
const M = { l: 46, r: 12, t: 12, b: 38 };

export function CrossSection({
  data,
  station,
  colours,
}: {
  data: ReturnType<typeof profile>;
  station: number;
  colours: Record<string, string>;
}) {
  const { t } = useI18n();
  const flightIds = Object.keys(data.flights);
  const series = [
    { key: 'okd', label: t('xsOkd'), values: data.okd, cls: 'xs-okd', colour: undefined as string | undefined },
    { key: 'ep', label: t('xsEp'), values: data.ep, cls: 'xs-ep', colour: undefined as string | undefined },
    ...flightIds.map((id) => ({ key: id, label: id, values: data.flights[id], cls: 'xs-flight', colour: colours[id] })),
  ];
  const finite = series.flatMap((s) => s.values).filter(Number.isFinite);
  const title = t('xsStation', { station: formatStation(station) });
  if (!finite.length) return <p className="xs-empty">{t('xsNoData')}</p>;

  const { offsets } = data;
  const x0 = offsets[0];
  const x1 = offsets[offsets.length - 1];
  const yLo = Math.min(...finite) - 0.3;
  const yHi = Math.max(...finite) + 0.3;
  const yTicks = niceTicks(yLo, yHi);
  const xTicks = niceTicks(x0, x1, 6);
  const sx = (o: number) => M.l + ((o - x0) / (x1 - x0 || 1)) * (W - M.l - M.r);
  const sy = (z: number) => H - M.b - ((z - yLo) / (yHi - yLo)) * (H - M.t - M.b);
  const d = (run: [number, number][]) => run.map(([i, v], k) => `${k ? 'L' : 'M'}${sx(offsets[i]).toFixed(1)} ${sy(v).toFixed(1)}`).join('');

  return (
    <figure className="xs">
      <figcaption className="xs-title">{title}</figcaption>
      <svg className="xs-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title}>
        {yTicks.map((v) => (
          <g key={`y${v}`}>
            <line className="xs-grid" x1={M.l} x2={W - M.r} y1={sy(v)} y2={sy(v)} />
            <text className="xs-tick" x={M.l - 6} y={sy(v)} textAnchor="end" dominantBaseline="middle">{v}</text>
          </g>
        ))}
        {xTicks.map((v) => (
          <g key={`x${v}`}>
            <line className={v === 0 ? 'xs-grid xs-axis' : 'xs-grid'} x1={sx(v)} x2={sx(v)} y1={M.t} y2={H - M.b} />
            <text className="xs-tick" x={sx(v)} y={H - M.b + 14} textAnchor="middle">{v}</text>
          </g>
        ))}
        {series.map((s) =>
          segments(s.values).map((run, k) => (
            <path key={`${s.key}-${k}`} className={`xs-line ${s.cls}`} d={d(run)} style={s.colour ? { stroke: s.colour } : undefined} />
          )),
        )}
        <text className="xs-label" x={(M.l + W - M.r) / 2} y={H - 4} textAnchor="middle">{t('xsOffset')}</text>
        <text className="xs-label" transform={`translate(11 ${(M.t + H - M.b) / 2}) rotate(-90)`} textAnchor="middle">{t('xsHeight')}</text>
      </svg>
      <ul className="xs-legend">
        {series.map((s) => (
          <li key={s.key}>
            <svg width="22" height="8" aria-hidden="true">
              <line className={`xs-line ${s.cls}`} x1="0" x2="22" y1="4" y2="4" style={s.colour ? { stroke: s.colour } : undefined} />
            </svg>
            {s.label}
          </li>
        ))}
      </ul>
    </figure>
  );
}
