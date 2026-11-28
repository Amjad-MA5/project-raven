import { useRef, useState } from 'react';
import type { KeyboardEvent, PointerEvent } from 'react';
import { useI18n } from '../i18n.ts';
import { STATE_COLOURS } from './render.ts';
import { stationLabel } from './strip.ts';
import type { stripStates } from './strip.ts';
import './roadstrip.css';

const DRAG_PX = 4;
const TICK_M = 200;
const colour = (n: number) => STATE_COLOURS[n] ?? 'var(--hairline)';

export function RoadStrip({ cells, length, onPick, onRange, highlight }: {
  cells: ReturnType<typeof stripStates>;
  length: number;
  onPick(station: number): void;
  onRange(from: number, to: number): void;
  highlight?: { from: number; to: number };
}) {
  const { t } = useI18n();
  const bar = useRef<HTMLDivElement>(null);
  const down = useRef<{ x: number; id: number; dragging: boolean } | null>(null);
  const [sel, setSel] = useState<{ a: number; b: number } | null>(null); // bucket indices
  const [cursor, setCursor] = useState(0);
  const pct = (m: number) => `${(m / length) * 100}%`;

  const bucketAt = (clientX: number) => {
    const r = bar.current!.getBoundingClientRect();
    const station = Math.min(Math.max(((clientX - r.left) / r.width) * length, 0), length);
    const i = cells.findIndex((c) => station < c.to);
    return { station, i: i < 0 ? cells.length - 1 : i };
  };
  const label = (i: number) => {
    const c = cells[i];
    return `${t('stripRange', { from: stationLabel(c.from), to: stationLabel(c.to) })}: ${t(`state${c.dominant}` as 'state0')}`;
  };

  const onDown = (e: PointerEvent) => {
    if (!cells.length) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    down.current = { x: e.clientX, id: e.pointerId, dragging: false };
    setSel({ a: bucketAt(e.clientX).i, b: bucketAt(e.clientX).i });
  };
  const onMove = (e: PointerEvent) => {
    const d = down.current;
    if (!d) return;
    if (Math.abs(e.clientX - d.x) > DRAG_PX) d.dragging = true;
    if (d.dragging) setSel((s) => s && { ...s, b: bucketAt(e.clientX).i });
  };
  const onUp = (e: PointerEvent) => {
    const d = down.current;
    down.current = null;
    if (!d) return;
    const here = bucketAt(e.clientX);
    if (d.dragging && sel) {
      const [a, b] = [Math.min(sel.a, here.i), Math.max(sel.a, here.i)];
      onRange(cells[a].from, cells[b].to);
    } else {
      setCursor(here.i);
      onPick(here.station);
    }
    setSel(null);
  };
  const onKey = (e: KeyboardEvent) => {
    if (e.key === 'ArrowLeft') setCursor((c) => Math.max(0, c - 1));
    else if (e.key === 'ArrowRight') setCursor((c) => Math.min(cells.length - 1, c + 1));
    else if (e.key === 'Enter' && cells[cursor]) onPick((cells[cursor].from + cells[cursor].to) / 2);
    else return;
    e.preventDefault();
  };

  const ticks = Array.from({ length: Math.floor(length / TICK_M) + 1 }, (_, k) => k * TICK_M);
  const selBox = sel && cells.length ? { from: cells[Math.min(sel.a, sel.b)].from, to: cells[Math.max(sel.a, sel.b)].to } : null;
  const overlay = (r: { from: number; to: number }, cls: string) => (
    <div className={cls} style={{ left: pct(r.from), width: pct(r.to - r.from) }} />
  );

  return (
    <section className="strip">
      <div className="strip-head">
        <h3 className="strip-title">{t('stripTitle')}</h3>
        <span className="strip-hint">{t('stripHint')}</span>
      </div>
      <div
        ref={bar}
        className="strip-bar"
        tabIndex={0}
        role="slider"
        aria-label={t('stripTitle')}
        aria-valuemin={0}
        aria-valuemax={Math.round(length)}
        aria-valuenow={Math.round(cells[cursor]?.from ?? 0)}
        aria-valuetext={cells[cursor] ? label(cursor) : undefined}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={() => { down.current = null; setSel(null); }}
        onKeyDown={onKey}
      >
        {cells.map((c, i) => (
          <div
            key={i}
            className="strip-seg"
            title={label(i)}
            style={{ left: pct(c.from), width: pct(c.to - c.from), background: colour(c.dominant) }}
          />
        ))}
        {highlight && overlay(highlight, 'strip-highlight')}
        {selBox && overlay(selBox, 'strip-selection')}
        {cells[cursor] && overlay(cells[cursor], 'strip-cursor')}
      </div>
      <div className="strip-ticks" aria-hidden="true">
        {ticks.map((m) => (
          <span key={m} className="strip-tick" style={{ left: pct(m) }}>{stationLabel(m)}</span>
        ))}
      </div>
      <ul className="strip-legend">
        {[0, 1, 2, 3, 4].map((n) => (
          <li key={n}><i style={{ background: colour(n) }} />{t(`state${n}` as 'state0')}</li>
        ))}
      </ul>
    </section>
  );
}
