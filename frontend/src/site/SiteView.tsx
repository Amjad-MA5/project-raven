import { Box, Columns2, FolderOpen, Hand, Pentagon, Ruler, Spline } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { Format } from '../format.ts';
import { useI18n } from '../i18n.ts';
import { BillCheck } from './BillCheck.tsx';
import type { Bounds, Ring, SiteBundle } from './bundle.ts';
import { CrossSection } from './CrossSection.tsx';
import { cellsBounds, change, classify, cutFill, footprint, MAX_OFFSET_M, polygonCells, profile, sectionCells, sectionQuantities, stationOf, union } from './grid.ts';
import { heatmap, maskImage, STATE_COLOURS, stateImage } from './render.ts';
import { RoadStrip } from './RoadStrip.tsx';
import { fitBounds, SiteMap, type MapLayers, type MapView, type Shape, type Tool } from './SiteMap.tsx';
import { stripStates } from './strip.ts';

const TOOLS: { id: Tool; icon: typeof Hand; key: 'toolPan' | 'toolDistance' | 'toolArea' | 'toolVolume' | 'toolSection' }[] = [
  { id: 'pan', icon: Hand, key: 'toolPan' },
  { id: 'distance', icon: Ruler, key: 'toolDistance' },
  { id: 'area', icon: Pentagon, key: 'toolArea' },
  { id: 'volume', icon: Box, key: 'toolVolume' },
  { id: 'section', icon: Spline, key: 'toolSection' },
];
const LAYERS: (keyof MapLayers)[] = ['image', 'design', 'cutfill', 'progress', 'mask'];
const LAYER_KEY = { image: 'layerImage', design: 'layerDesign', cutfill: 'layerCutfill', progress: 'layerProgress', mask: 'layerMask' } as const;
const UNIT: Record<string, string> = { '01.0020': 'm3', '01.0030': 'm3' };

type Measure = { kind: 'distance'; m: number } | { kind: 'area'; m2: number } | { kind: 'volume'; cells: Uint8Array } | { kind: 'offAxis' };

const ringLength = (r: Ring) => r.slice(1).reduce((s, p, i) => s + Math.hypot(p[0] - r[i][0], p[1] - r[i][1]), 0);
const ringArea = (r: Ring) => Math.abs(r.reduce((s, p, i) => { const q = r[(i + 1) % r.length]; return s + p[0] * q[1] - q[0] * p[1]; }, 0)) / 2;

function axisBounds(axis: [number, number, number][], from = -Infinity, to = Infinity, pad = 80): Bounds {
  const pts = axis.filter((p) => p[2] >= from && p[2] <= to);
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  return [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) + pad, Math.max(...ys) + pad];
}

/** Shown on the Site tab when no bundle is loaded. */
export function SiteEmpty({ onOpenFolder, error }: { onOpenFolder(files: FileList): void; error?: string }) {
  const { t } = useI18n();
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => input.current?.setAttribute('webkitdirectory', ''), []);
  return (
    <div className="site-empty">
      <p>{t('siteEmpty')}</p>
      {error && <p className="site-error" role="alert">{error}</p>}
      <label className="btn btn-primary">
        <FolderOpen size={16} aria-hidden /> {t('siteOpen')}
        <input ref={input} type="file" multiple hidden onChange={(e) => e.target.files?.length && onOpenFolder(e.target.files)} />
      </label>
    </div>
  );
}

interface Props {
  bundle: SiteBundle;
  fmt: Format;
  /** Flights matched from the import step, by date. */
  initialPair?: { a: string; b: string };
  /** A station range sent from the bill ("show on map"); a new key re-focuses. */
  focusRange?: { from: number; to: number; key: number };
  onShowInBill(from: number, to: number): void;
}

export function SiteView({ bundle, fmt, initialPair, focusRange, onShowInBill }: Props) {
  const { t } = useI18n();
  const { flights, design, grid } = bundle;
  const ids = flights.map((f) => f.id);
  const [a, setA] = useState(initialPair?.a ?? ids[Math.max(0, ids.length - 2)]);
  const [b, setB] = useState(initialPair?.b ?? ids[ids.length - 1]);
  const [layers, setLayers] = useState<MapLayers>({ image: true, design: true, cutfill: true, progress: false, mask: false });
  const [deadband, setDeadband] = useState(0.1);
  const [tool, setTool] = useState<Tool>('pan');
  const [swipeX, setSwipeX] = useState<number | null>(null);
  const [view, setView] = useState<MapView>(() => fitBounds(axisBounds(design.axis), 900, 600));
  const [fit, setFit] = useState<{ bounds: Bounds; key: number }>({ bounds: axisBounds(design.axis), key: 0 });
  const [range, setRange] = useState<{ from: number; to: number } | null>(null);
  const [measure, setMeasure] = useState<Measure | null>(null);
  const [section, setSection] = useState<number | null>(null);

  useEffect(() => {
    if (initialPair) {
      setA(initialPair.a);
      setB(initialPair.b);
    }
  }, [initialPair?.a, initialPair?.b]); // eslint-disable-line react-hooks/exhaustive-deps

  const fa = flights.find((f) => f.id === a) ?? flights[0];
  const fb = flights.find((f) => f.id === b) ?? flights[flights.length - 1];
  const q = bundle.quality.find((x) => x.from === fa.id && x.to === fb.id);
  const foot = useMemo(() => footprint(design.okd, design.ep), [design]);
  const dz = useMemo(() => change(fa.dem, fb.dem, q?.biasM ?? 0), [fa, fb, q]);
  const mask = useMemo(() => union(fa.mask, fb.mask), [fa, fb]);
  const heat = useMemo(() => heatmap(dz, foot, deadband), [dz, foot, deadband]);
  const states = useMemo(() => classify(fb.dem, design.okd, design.ep), [fb, design]);
  const length = design.axis[design.axis.length - 1][2];
  const offMain = !!range && range.from >= length - 0.05;
  const rangeCells = useMemo(() => (offMain && range ? sectionCells(grid, design.axis, foot, range.from, range.to) : null), [offMain, range, grid, design, foot]);
  const overlays = useMemo(
    () => ({ heat, states: stateImage(states), mask: mask && maskImage(mask), range: rangeCells ? maskImage(rangeCells, [111, 178, 214, 220]) : undefined }),
    [heat, states, mask, rangeCells],
  );

  useEffect(() => {
    if (!focusRange) return;
    const { from, to } = focusRange;
    setRange({ from, to });
    // The rows past the axis end are the junction cells off the main road: frame those, not the end point.
    const cb = from >= length - 0.05 ? cellsBounds(grid, sectionCells(grid, design.axis, foot, from, to)) : null;
    const bounds: Bounds = cb ? [cb[0] - 20, cb[1] - 20, cb[2] + 20, cb[3] + 20] : axisBounds(design.axis, from, to, 60);
    setFit({ bounds, key: focusRange.key + 1 });
  }, [focusRange?.key]); // eslint-disable-line react-hooks/exhaustive-deps
  const raw = useMemo(() => cutFill(dz, foot, deadband, undefined, grid.cellM), [dz, foot, deadband, grid]);
  const clean = useMemo(() => (mask ? cutFill(dz, foot, deadband, mask, grid.cellM) : null), [dz, foot, deadband, mask, grid]);
  const stateAreas = useMemo(() => {
    const n = [0, 0, 0, 0, 0];
    for (let i = 0; i < states.length; i++) if (foot[i] && states[i] < 5) n[states[i]]++;
    return n.map((c) => c * grid.cellM ** 2);
  }, [states, foot, grid]);
  const strip = useMemo(() => stripStates(bundle, states), [bundle, states]);
  const rangeQ = useMemo(() => (range ? sectionQuantities(bundle, range.from, range.to) : null), [bundle, range]);
  const xs = useMemo(() => (section === null ? null : profile(bundle, section, [fa.id, fb.id])), [bundle, section, fa, fb]);
  // Worked out on render so a new pair, deadband or mask updates a drawn volume.
  const volume = useMemo(
    () => (measure?.kind === 'volume' ? { raw: cutFill(dz, measure.cells, deadband, undefined, grid.cellM), clean: mask ? cutFill(dz, measure.cells, deadband, mask, grid.cellM) : null } : null),
    [measure, dz, deadband, mask, grid],
  );

  const onShape = (s: Shape) => {
    if (s.kind === 'section') {
      const p = stationOf(design.axis, s.x, s.y);
      if (!p.onAxis || Math.abs(p.offset) > MAX_OFFSET_M) {
        setMeasure({ kind: 'offAxis' });
        return;
      }
      setMeasure(null);
      setSection(p.station);
    } else if (s.kind === 'distance') setMeasure({ kind: 'distance', m: ringLength(s.ring) });
    else if (s.kind === 'area') setMeasure({ kind: 'area', m2: ringArea(s.ring) });
    else setMeasure({ kind: 'volume', cells: polygonCells(grid, s.ring) });
  };

  const vol = (v: number) => `${fmt.num(v, 0)} m³`;
  const totals = (r: ReturnType<typeof cutFill>, label: string) => (
    <tr>
      <th scope="row">{label}</th>
      <td className="num cut">{vol(r.cutM3)}</td>
      <td className="num fill">{vol(r.fillM3)}</td>
      <td className="num">{vol(r.netM3)}</td>
    </tr>
  );
  const totalsTable = (r: ReturnType<typeof cutFill>, c: ReturnType<typeof cutFill> | null) => (
    <table className="site-totals">
      <thead>
        <tr>
          <th />
          <th className="num">{t('cut')}</th>
          <th className="num">{t('fill')}</th>
          <th className="num">{t('net')}</th>
        </tr>
      </thead>
      <tbody>
        {totals(r, t('raw'))}
        {c ? totals(c, t('clean')) : (
          <tr>
            <td colSpan={4} className="sub">{t('noMask')}</td>
          </tr>
        )}
      </tbody>
    </table>
  );

  return (
    <div className="site">
      <aside className="site-left">
        <h3>{t('siteLayers')}</h3>
        {LAYERS.map((k) => (
          <label key={k} className="site-check">
            <input type="checkbox" checked={layers[k]} onChange={(e) => setLayers({ ...layers, [k]: e.target.checked })} />
            {t(LAYER_KEY[k])}
          </label>
        ))}
        {layers.progress && (
          <ul className="site-legend">
            {STATE_COLOURS.map((c, i) => (
              <li key={c}>
                <span style={{ background: c }} aria-hidden /> {t(`state${i}` as 'state0')}
              </li>
            ))}
          </ul>
        )}
        {layers.cutfill && (
          <div className="site-ramp" aria-hidden>
            <span>{t('cut')}</span>
            <i />
            <span>{t('fill')}</span>
          </div>
        )}
        <h3>{t('siteTools')}</h3>
        <div className="site-tools" role="radiogroup" aria-label={t('siteTools')}>
          {TOOLS.map(({ id, icon: Icon, key }) => (
            <button key={id} type="button" role="radio" aria-checked={tool === id} className={`site-tool${tool === id ? ' is-on' : ''}`} onClick={() => setTool(id)} title={t(key)}>
              <Icon size={16} aria-hidden /> {t(key)}
            </button>
          ))}
        </div>
        <p className="sub">{t('toolHint')}</p>
      </aside>

      <div className="site-centre">
        <SiteMap
          bundle={bundle}
          flight={fb.id}
          layers={layers}
          overlays={overlays}
          view={view}
          onView={setView}
          swipe={swipeX === null ? null : { a: fa.id, b: fb.id, x: swipeX }}
          onSwipe={setSwipeX}
          tool={tool}
          onShape={onShape}
          highlight={range ?? undefined}
          fit={fit}
        />
        <RoadStrip
          cells={strip}
          length={length}
          onPick={(s) => setSection(s)}
          onRange={(from, to) => setRange({ from, to })}
          highlight={range ?? undefined}
        />
        {xs && section !== null && <CrossSection data={xs} station={section} colours={{ [fa.id]: 'var(--previous)', [fb.id]: 'var(--accent)' }} />}
      </div>

      <aside className="site-right">
        <div className="site-pair">
          <label>
            {t('flightA')}
            <select value={fa.id} onChange={(e) => setA(e.target.value)}>
              {ids.map((id) => <option key={id} value={id}>{fmt.date(id)}</option>)}
            </select>
          </label>
          <label>
            {t('flightB')}
            <select value={fb.id} onChange={(e) => setB(e.target.value)}>
              {ids.map((id) => <option key={id} value={id}>{fmt.date(id)}</option>)}
            </select>
          </label>
          <button type="button" className={`btn${swipeX !== null ? ' is-on' : ''}`} aria-pressed={swipeX !== null} onClick={() => setSwipeX(swipeX === null ? 0.5 : null)}>
            <Columns2 size={16} aria-hidden /> {t('swipe')}
          </button>
        </div>
        <label className="site-deadband">
          {t('deadband', { cm: fmt.num(deadband * 100, 0) })}
          <input type="range" min={0} max={0.3} step={0.01} value={deadband} onChange={(e) => setDeadband(Number(e.target.value))} />
        </label>

        <h3>{t('totals')}</h3>
        {totalsTable(raw, clean)}

        <BillCheck q={q} countedM2={raw.areaM2} fmt={fmt} />

        {measure && (
          <section className="site-measure" aria-live="polite">
            <h3>{t('measureResult')}</h3>
            {measure.kind === 'distance' && <p>{t('distanceResult', { m: fmt.num(measure.m, 1) })}</p>}
            {measure.kind === 'area' && <p>{t('areaResult', { m2: fmt.num(measure.m2, 0) })}</p>}
            {volume && totalsTable(volume.raw, volume.clean)}
            {measure.kind === 'offAxis' && <p>{t('offAxis')}</p>}
          </section>
        )}

        {range && rangeQ && (
          <section className="site-range">
            <h3>{offMain ? t('rangeOffMain') : t('rangeTitle', { from: fmt.station(range.from), to: fmt.station(Math.min(range.to, length)) })}</h3>
            <table className="site-totals">
              <thead>
                <tr>
                  <th />
                  <th className="num">{t('colPrevious')}</th>
                  <th className="num">{t('colToDate')}</th>
                  <th className="num">{t('colPeriod')}</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(rangeQ).map(([oz, v]) => (
                  <tr key={oz}>
                    <th scope="row" className="mono">{oz}</th>
                    <td className="num">{fmt.qty(v.previous, UNIT[oz] ?? 'm2')}</td>
                    <td className="num">{fmt.qty(v.cumulative, UNIT[oz] ?? 'm2')}</td>
                    <td className="num">{fmt.qty(v.cumulative - v.previous, UNIT[oz] ?? 'm2')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="site-range-actions">
              <button type="button" className="btn btn-primary" onClick={() => onShowInBill(range.from, range.to)}>{t('rangeShowInBill')}</button>
              <button type="button" className="btn" onClick={() => setRange(null)}>{t('rangeClear')}</button>
            </div>
          </section>
        )}

        <h3>{t('stateAreas', { date: fmt.date(fb.id) })}</h3>
        <ul className="site-states">
          {stateAreas.map((m2, i) => (
            <li key={i}>
              <span style={{ background: STATE_COLOURS[i] }} aria-hidden />
              {t(`state${i}` as 'state0')}
              <span className="num">{fmt.num(m2, 0)} m²</span>
            </li>
          ))}
        </ul>
      </aside>
    </div>
  );
}
