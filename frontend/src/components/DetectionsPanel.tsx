import { ChevronRight } from 'lucide-react';
import { Fragment, useMemo, useState } from 'react';
import type { Format } from '../format.ts';
import { useI18n } from '../i18n.ts';
import type { JobEvidence } from '../lib/processing/api.ts';
import { evidenceSections } from '../lib/processing/evidence.ts';
import { Term } from './Term.tsx';

interface Props {
  evidence: JobEvidence;
  fmt: Format;
}

/** The objects behind the counted quantities, per item and road section, from the processing service. */
export function DetectionsPanel({ evidence, fmt }: Props) {
  const i18n = useI18n();
  const { t } = i18n;
  const h = (k: Parameters<typeof t>[0]) => <Term text={t(k)} />;
  const floor = Math.min(...evidence.items.map((i) => i.min_score), 1);
  const [minScore, setMinScore] = useState(floor);
  const [open, setOpen] = useState<Set<string>>(new Set());
  const sections = useMemo(() => evidenceSections(evidence, minScore), [evidence, minScore]);
  const date = (flight: 'previous' | 'current') => evidence.items.find((i) => i.flight === flight)?.date ?? '';
  const flights = (['previous', 'current'] as const).filter((f) => evidence.items.some((i) => i.flight === f));
  const toggle = (key: string) =>
    setOpen((o) => {
      const next = new Set(o);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });

  return (
    <div className="detections">
      <p className="muted">{t('detLead', { crs: evidence.crs ?? '–' })}</p>
      <ul className="detections-sources">
        {evidence.items.map((i) => (
          <li key={`${i.oz}-${i.flight}`}>
            <span className="mono">{i.oz}</span> · {fmt.date(i.date)} · {i.file_name} ·{' '}
            {t('detObjects', { count: i.boxes.filter((b) => b.counted).length })} ·{' '}
            {t(i.source === 'dashboard' ? 'detSourceDashboard' : 'detSourceScan')}
            {i.road_map ? `, ${t('detRoadMap', { file: i.road_map })}` : ''}
          </li>
        ))}
      </ul>
      <label className="detections-score">
        {h('detMinScore')} <strong className="mono">{fmt.num(minScore, 2)}</strong>
        <input
          type="range"
          min={floor}
          max={0.95}
          step={0.05}
          value={minScore}
          onChange={(e) => setMinScore(Number(e.target.value))}
        />
        <span className="muted">{t('detMinScoreNote')}</span>
      </label>
      {!sections.length ? (
        <div className="empty">{t('detNone')}</div>
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th aria-label="" />
                <th>{h('colOz')}</th>
                <th>{h('colStation')}</th>
                {flights.map((f) => (
                  <th key={f} className="num">{fmt.date(date(f))}</th>
                ))}
                <th className="num">{h('detListed')}</th>
              </tr>
            </thead>
            <tbody>
              {sections.map((s) => {
                const key = `${s.oz}-${s.from ?? 'site'}`;
                const isOpen = open.has(key);
                return (
                  <Fragment key={key}>
                    <tr className="detections-row" onClick={() => toggle(key)}>
                      <td>
                        <button
                          type="button"
                          className="chevron"
                          aria-expanded={isOpen}
                          aria-label={t('detShowBoxes')}
                          onClick={(e) => {
                            e.stopPropagation();
                            toggle(key);
                          }}
                        >
                          <ChevronRight size={16} />
                        </button>
                      </td>
                      <td className="mono">{s.oz}</td>
                      <td className="mono">
                        {s.from === null || s.to === null ? t('detWholeSite') : `${fmt.station(s.from)}–${fmt.station(s.to)}`}
                      </td>
                      {flights.map((f) => (
                        <td key={f} className="num">{s[f]}</td>
                      ))}
                      <td className="num muted">{s.boxes.length}</td>
                    </tr>
                    {isOpen && (
                      <tr className="sections">
                        <td colSpan={4 + flights.length}>
                          <div className="sections-inner">
                            <table>
                              <thead>
                                <tr>
                                  <th>{h('detFlight')}</th>
                                  <th>{h('detClass')}</th>
                                  <th className="num">{h('detScore')}</th>
                                  <th className="num">{h('colStation')}</th>
                                  <th className="num">{h('detOffset')}</th>
                                  <th className="num">{h('detEasting')}</th>
                                  <th className="num">{h('detNorthing')}</th>
                                  <th />
                                </tr>
                              </thead>
                              <tbody>
                                {s.boxes.map(({ flight, date: d, box }, n) => (
                                  <tr key={n} className={box.counted ? '' : 'is-not-counted'}>
                                    <td>{fmt.date(d)}</td>
                                    <td>{box.cls}</td>
                                    <td className="num">{fmt.num(box.score, 2)}</td>
                                    <td className="num mono">{box.station === null ? '–' : fmt.station(box.station)}</td>
                                    <td className="num">{box.offset === null ? '–' : `${fmt.num(box.offset, 1)} m`}</td>
                                    <td className="num mono">{fmt.num(box.centre[0], 2)}</td>
                                    <td className="num mono">{fmt.num(box.centre[1], 2)}</td>
                                    <td className="muted">
                                      {box.counted
                                        ? ''
                                        : t('detNotCounted', {
                                            max: fmt.num(evidence.items.find((i) => i.flight === flight && i.oz === s.oz)?.max_offset_m ?? 0, 0),
                                          })}
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
