import { ChevronRight, MapPin } from 'lucide-react';
import { Fragment, useEffect, useRef, useState } from 'react';
import type { Format } from '../format.ts';
import { useI18n } from '../i18n.ts';
import { canBill, periodQty, type BillingSummary, type ItemSummary } from '../lib/billing.ts';
import type { Measurement, Risk } from '../lib/types.ts';
import { RiskCounts } from './RiskBits.tsx';
import './quantities-map.css';

export interface Focus {
  oz: string;
  rowIds: string[];
}

interface Props {
  summary: BillingSummary;
  byRow: Map<string, Risk[]>;
  fmt: Format;
  focus: Focus | null;
  onToggle: (id: string, include: boolean) => void;
  onShowOnMap?: (from: number, to: number) => void;
}

const COLUMNS = 11;

function ShareBar({ s, fmt }: { s: ItemSummary; fmt: Format }) {
  if (s.shareOfContract === null || !s.item) return <span className="muted">–</span>;
  const scale = Math.max(1, s.shareOfContract);
  const prev = Math.max(0, s.previous / s.item.qty / scale);
  const period = Math.max(0, s.period / s.item.qty / scale);
  return (
    <span className="share">
      <span className={`bar${s.shareOfContract > 1.1 ? ' over' : ''}`} aria-hidden>
        <span className="bar-prev" style={{ width: `${prev * 100}%` }} />
        <span className="bar-period" style={{ left: `${prev * 100}%`, width: `${period * 100}%` }} />
      </span>
      {fmt.percent(s.shareOfContract)}
    </span>
  );
}

/** Final quantity at completion, what remains and the share built; '–' where the pipeline gave no final quantity. */
function FinalCells({ rows, built, unit, fmt }: { rows: Measurement[]; built: number; unit: string; fmt: Format }) {
  const finals = rows.filter((m) => m.qtyFinal !== undefined);
  const final = finals.reduce((sum, m) => sum + m.qtyFinal!, 0);
  if (!finals.length) return <><td className="num">–</td><td className="num">–</td><td className="num">–</td></>;
  return (
    <>
      <td className="num">{fmt.qty(final, unit)}</td>
      <td className="num">{fmt.qty(Math.max(final - built, 0), unit)}</td>
      <td className="num">{final === 0 ? '–' : fmt.percent(Math.min(built / final, 1))}</td>
    </>
  );
}

function groupLabel(s: ItemSummary): string {
  return s.categories
    .filter((c) => c.rnoPart || c.label)
    .map((c) => [c.rnoPart, c.label].filter(Boolean).join(' '))
    .join(' › ');
}

export function QuantitiesTable({ summary, byRow, fmt, focus, onToggle, onShowOnMap }: Props) {
  const i18n = useI18n();
  const { t } = i18n;
  const [open, setOpen] = useState<Set<string>>(new Set());
  const rowRefs = useRef(new Map<string, HTMLTableRowElement>());

  useEffect(() => {
    if (!focus) return;
    setOpen((prev) => new Set(prev).add(focus.oz));
    requestAnimationFrame(() => rowRefs.current.get(focus.oz)?.scrollIntoView({ block: 'center', behavior: 'smooth' }));
  }, [focus]);

  const toggleOpen = (oz: string) =>
    setOpen((prev) => {
      const next = new Set(prev);
      if (next.has(oz)) next.delete(oz);
      else next.add(oz);
      return next;
    });

  const groups = new Map<string, ItemSummary[]>();
  for (const s of summary.items) groups.set(groupLabel(s), [...(groups.get(groupLabel(s)) ?? []), s]);
  if (summary.unmatched.length) groups.set(`\u0000${t('notInContract')}`, summary.unmatched);

  const hasFinal = [...summary.items, ...summary.unmatched].some((s) => s.rows.some((m) => m.qtyFinal !== undefined));
  const columns = COLUMNS + (hasFinal ? 3 : 0);
  const finalHeads = hasFinal && (
    <>
      <th className="num">{t('colFinal')}</th>
      <th className="num">{t('colRemaining')}</th>
      <th className="num">{t('colComplete')}</th>
    </>
  );

  const sideText = (m: Measurement) => t(m.side === 'L' ? 'sideL' : m.side === 'R' ? 'sideR' : 'sideB');

  const sections = (s: ItemSummary) => (
    <tr className="sections">
      <td colSpan={columns}>
        <div className="sections-inner">
          <table>
            <thead>
              <tr>
                <th>{t('colStation')}</th>
                <th>{t('colSide')}</th>
                <th className="num">{t('colPrevious')}</th>
                <th className="num">{t('colTotal')}</th>
                <th className="num">{t('colPeriod')}</th>
                {finalHeads}
                <th className="num">{t('colUncertainty')}</th>
                <th>{t('colEvidence')}</th>
                <th>{t('colMethod')}</th>
                <th>{t('colStatus')}</th>
                <th aria-label="Risks" />
                <th>{t('colBill')}</th>
              </tr>
            </thead>
            <tbody>
              {s.rows.map((m) => {
                const rowRisks = byRow.get(m.id) ?? [];
                const included = summary.included.has(m.id);
                const billable = canBill(rowRisks);
                const reason = rowRisks.find((r) => r.severity === 'critical');
                const focused = focus?.rowIds.includes(m.id);
                return (
                  <tr key={m.id} className={`${included ? '' : 'is-excluded'}${focused ? ' is-focused' : ''}`}>
                    <td className="mono">
                      {fmt.station(m.stationFrom)}–{fmt.station(m.stationTo)}
                      {onShowOnMap && (
                        <button
                          type="button"
                          className="map-btn"
                          aria-label={t('showOnMap')}
                          title={t('showOnMap')}
                          onClick={(e) => { e.stopPropagation(); onShowOnMap(m.stationFrom, m.stationTo); }}
                        >
                          <MapPin size={14} />
                        </button>
                      )}
                    </td>
                    <td>{sideText(m)}</td>
                    <td className="num">{fmt.qty(m.qtyPrevious, m.unit)}</td>
                    <td className="num">{fmt.qty(m.qtyCumulative, m.unit)}</td>
                    <td className="num">{fmt.qty(periodQty(m), m.unit)}</td>
                    {hasFinal && <FinalCells rows={[m]} built={m.qtyCumulative} unit={m.unit} fmt={fmt} />}
                    <td className="num">{fmt.qty(m.uncertainty, m.unit)}</td>
                    <td className="mono">{m.evidenceRef ?? '–'}</td>
                    <td>{m.method || '–'}</td>
                    <td>
                      <span className={`pill ${m.status === 'ok' ? 'pill-neutral' : 'pill-warning'}`} title={m.note}>
                        {t(m.status === 'ok' ? 'statusOk' : 'statusCheck')}
                      </span>
                    </td>
                    <td><RiskCounts risks={rowRisks} i18n={i18n} /></td>
                    <td className="bill-cell">
                      <label title={!billable && reason ? t('cannotBill', { reason: i18n.risk(reason.code).title }) : undefined}>
                        <input
                          id={`bill-${m.id}`}
                          type="checkbox"
                          checked={included}
                          disabled={!billable}
                          onChange={(e) => onToggle(m.id, e.target.checked)}
                        />
                        <span className="sr-only">{t('colBill')}</span>
                      </label>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </td>
    </tr>
  );

  if (!summary.items.length && !summary.unmatched.length) return <div className="empty">{t('noData')}</div>;

  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>{t('colOz')}</th>
            <th>{t('colText')}</th>
            <th>{t('colUnit')}</th>
            <th className="num">{t('colContract')}</th>
            <th className="num">{t('colPrevious')}</th>
            <th className="num">{t('colPeriod')}</th>
            <th className="num">{t('colTotal')}</th>
            {finalHeads}
            <th className="num">{t('colShare')}</th>
            <th className="num">{t('colUncertainty')}</th>
            <th className="num">{t('colAmount')}</th>
            <th aria-label="Risks" />
          </tr>
        </thead>
        <tbody>
          {[...groups.entries()].map(([label, items]) => {
            const unmatched = label.startsWith('\u0000');
            const subtotal = items.reduce((sum, s) => sum + s.periodCents, 0);
            return (
              <Fragment key={label}>
                <tr className="group-row">
                  <td colSpan={columns - 2}>{unmatched ? label.slice(1) : label}</td>
                  <td className="num">{unmatched ? '' : fmt.money(subtotal)}</td>
                  <td />
                </tr>
                {items.map((s) => {
                  const isOpen = open.has(s.oz);
                  const note = s.rows.find((m) => m.note)?.note;
                  // Outside the contract nothing is billed; show what was measured, the size of a change order.
                  const shown = s.item
                    ? s
                    : {
                        previous: s.rows.reduce((sum, m) => sum + m.qtyPrevious, 0),
                        period: s.rows.reduce((sum, m) => sum + periodQty(m), 0),
                        cumulative: s.rows.reduce((sum, m) => sum + m.qtyCumulative, 0),
                        uncertainty: s.rows.reduce((sum, m) => sum + m.uncertainty, 0),
                      };
                  return (
                    <Fragment key={s.oz}>
                      <tr
                        ref={(el) => {
                          if (el) rowRefs.current.set(s.oz, el);
                          else rowRefs.current.delete(s.oz);
                        }}
                        className={`item-row${focus?.oz === s.oz ? ' is-focused' : ''}`}
                        onClick={() => toggleOpen(s.oz)}
                      >
                        <td>
                          <span className="oz-cell">
                            <button
                              type="button"
                              className="chevron"
                              aria-expanded={isOpen}
                              aria-label={t('showSections', { oz: s.oz })}
                              onClick={(e) => { e.stopPropagation(); toggleOpen(s.oz); }}
                            >
                              <ChevronRight size={16} />
                            </button>
                            <span className="mono">{s.oz}</span>
                          </span>
                        </td>
                        <td className="text-cell">
                          <div>{s.item?.shortText ?? note ?? '–'}</div>
                          <div className="sub">
                            {s.rows.length ? t('sectionsBilled', { billed: s.included.length, all: s.rows.length }) : t('notMeasured')}
                          </div>
                        </td>
                        <td>{s.unit}</td>
                        <td className="num">{s.item ? fmt.qty(s.item.qty, s.unit) : '–'}</td>
                        <td className="num">{fmt.qty(shown.previous, s.unit)}</td>
                        <td className="num">{fmt.qty(shown.period, s.unit)}</td>
                        <td className="num"><strong>{fmt.qty(shown.cumulative, s.unit)}</strong></td>
                        {hasFinal && <FinalCells rows={s.item ? s.included : s.rows} built={shown.cumulative} unit={s.unit} fmt={fmt} />}
                        <td className="num"><ShareBar s={s} fmt={fmt} /></td>
                        <td className="num">{fmt.qty(shown.uncertainty, s.unit)}</td>
                        <td className="num">{s.item ? fmt.money(s.periodCents) : '–'}</td>
                        <td><RiskCounts risks={s.risks} i18n={i18n} /></td>
                      </tr>
                      {isOpen && sections(s)}
                    </Fragment>
                  );
                })}
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
