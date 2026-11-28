import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from 'react';
import type { Bounds, Flight, Ring, SiteBundle } from './bundle.ts';
import { stationOf } from './grid.ts';
import { hillshade, type Rgba } from './render.ts';

export type Tool = 'pan' | 'distance' | 'area' | 'volume' | 'section';
export interface MapLayers { image: boolean; design: boolean; cutfill: boolean; progress: boolean; mask: boolean }
/** Centre in EPSG:25832 metres and metres per CSS pixel. */
export interface MapView { cx: number; cy: number; mPerPx: number }
export type Shape = { kind: Exclude<Tool, 'pan' | 'section'>; ring: Ring } | { kind: 'section'; x: number; y: number };

interface Props {
  bundle: SiteBundle;
  /** Flight shown without swipe. */
  flight: string;
  layers: MapLayers;
  overlays: { heat?: Rgba; states?: Rgba; mask?: Rgba; range?: Rgba };
  view: MapView;
  onView(v: MapView): void;
  swipe: { a: string; b: string; x: number } | null;
  onSwipe(x: number): void;
  tool: Tool;
  onShape(shape: Shape): void;
  highlight?: { from: number; to: number };
  /** Fit the view to these bounds whenever `key` changes. */
  fit?: { bounds: Bounds; key: number };
}

const MIN_M = 0.05;
const MAX_M = 20;
const TILE_BELOW_M = 0.6;
const CLICK_PX = 4;
const BG = '#0d1420';

const canvases = new WeakMap<object, HTMLCanvasElement>();
function toCanvas(key: object, data: Uint8ClampedArray, w: number, h: number): HTMLCanvasElement {
  let c = canvases.get(key);
  if (!c) {
    c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    c.getContext('2d')!.putImageData(new ImageData(data, w, h), 0, 0);
    canvases.set(key, c);
  }
  return c;
}

const images = new Map<string, HTMLImageElement>();
function image(url: string, onLoad: () => void): HTMLImageElement | null {
  let img = images.get(url);
  if (!img) {
    img = new Image();
    img.decoding = 'async';
    img.onload = onLoad;
    img.src = url;
    images.set(url, img);
  }
  return img.complete && img.naturalWidth > 0 ? img : null;
}

export function fitBounds(b: Bounds, w: number, h: number, pad = 1.1): MapView {
  const mPerPx = Math.min(MAX_M, Math.max(MIN_M, Math.max((b[2] - b[0]) / w, (b[3] - b[1]) / h) * pad));
  return { cx: (b[0] + b[2]) / 2, cy: (b[1] + b[3]) / 2, mPerPx };
}

const fmtStation = (s: number) => `${Math.floor(s / 1000)}+${String(Math.round(s % 1000)).padStart(3, '0')}`;

export function SiteMap({ bundle, flight, layers, overlays, view, onView, swipe, onSwipe, tool, onShape, highlight, fit }: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 800, h: 560 });
  const [tick, setTick] = useState(0);
  const redraw = useCallback(() => setTick((t) => t + 1), []);
  const [draft, setDraft] = useState<Ring>([]);
  const [done, setDone] = useState<Shape | null>(null);
  const [hover, setHover] = useState<{ x: number; y: number } | null>(null);
  const drag = useRef<{ px: number; py: number; view: MapView; moved: boolean } | null>(null);
  const { grid } = bundle;

  useLayoutEffect(() => {
    const el = wrapRef.current!;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (fit) onView(fitBounds(fit.bounds, size.w, size.h));
  }, [fit?.key]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    setDraft([]);
    setDone(null);
  }, [tool]);

  const flights = useMemo(() => new Map(bundle.flights.map((f) => [f.id, f])), [bundle]);
  const gridBounds: Bounds = [grid.x0, grid.y0 - grid.height * grid.cellM, grid.x0 + grid.width * grid.cellM, grid.y0];

  const toWorld = (px: number, py: number) => ({ x: view.cx + (px - size.w / 2) * view.mPerPx, y: view.cy - (py - size.h / 2) * view.mPerPx });

  useEffect(() => {
    const canvas = canvasRef.current!;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(size.w * dpr);
    canvas.height = Math.round(size.h * dpr);
    const ctx = canvas.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = BG;
    ctx.fillRect(0, 0, size.w, size.h);
    const m = view.mPerPx;
    const vx0 = view.cx - (size.w / 2) * m;
    const vx1 = view.cx + (size.w / 2) * m;
    const vy0 = view.cy - (size.h / 2) * m;
    const vy1 = view.cy + (size.h / 2) * m;

    /** Draw only the visible part of an image covering world bounds b. */
    const blit = (img: CanvasImageSource, iw: number, ih: number, b: Bounds, smooth: boolean) => {
      const ix0 = Math.max(b[0], vx0);
      const ix1 = Math.min(b[2], vx1);
      const iy0 = Math.max(b[1], vy0);
      const iy1 = Math.min(b[3], vy1);
      if (ix1 <= ix0 || iy1 <= iy0) return;
      const kx = iw / (b[2] - b[0]);
      const ky = ih / (b[3] - b[1]);
      ctx.imageSmoothingEnabled = smooth;
      ctx.drawImage(img, (ix0 - b[0]) * kx, (b[3] - iy1) * ky, (ix1 - ix0) * kx, (iy1 - iy0) * ky,
        (ix0 - view.cx) / m + size.w / 2, (view.cy - iy1) / m + size.h / 2, (ix1 - ix0) / m, (iy1 - iy0) / m);
    };
    const layer = (rgba: Rgba, smooth = false) => blit(toCanvas(rgba, rgba.data, grid.width, grid.height), grid.width, grid.height, gridBounds, smooth);

    const base = (f: Flight | undefined) => {
      if (!f) return;
      let shade = canvases.get(f.dem);
      if (!shade) shade = toCanvas(f.dem, hillshade(f.dem, grid).data, grid.width, grid.height);
      blit(shade, grid.width, grid.height, gridBounds, true);
      if (!layers.image || !f.image) return;
      const ov = image(f.image.overview.url, redraw);
      if (ov) blit(ov, ov.naturalWidth, ov.naturalHeight, f.image.overview.bounds, true);
      if (m >= TILE_BELOW_M) return;
      for (const t of f.image.tiles) {
        if (t.bounds[2] < vx0 || t.bounds[0] > vx1 || t.bounds[3] < vy0 || t.bounds[1] > vy1) continue;
        const img = image(t.url, redraw);
        if (img) blit(img, img.naturalWidth, img.naturalHeight, t.bounds, true);
      }
    };

    if (swipe) {
      const cut = swipe.x * size.w;
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, cut, size.h);
      ctx.clip();
      base(flights.get(swipe.a));
      ctx.restore();
      ctx.save();
      ctx.beginPath();
      ctx.rect(cut, 0, size.w - cut, size.h);
      ctx.clip();
      base(flights.get(swipe.b));
      ctx.restore();
    } else base(flights.get(flight));
    if (layers.progress && overlays.states) layer(overlays.states);
    if (layers.cutfill && overlays.heat) layer(overlays.heat);
    if (layers.mask && overlays.mask) layer(overlays.mask);
    if (overlays.range) layer(overlays.range);
  }, [bundle, flight, layers, overlays, view, size, swipe, tick]); // eslint-disable-line react-hooks/exhaustive-deps

  // --- pointer ------------------------------------------------------------------------------------------
  const local = (e: { clientX: number; clientY: number }) => {
    const r = wrapRef.current!.getBoundingClientRect();
    return { px: e.clientX - r.left, py: e.clientY - r.top };
  };

  const finish = (ring: Ring) => {
    const pts = ring.filter((p, i) => i === 0 || Math.hypot(p[0] - ring[i - 1][0], p[1] - ring[i - 1][1]) > view.mPerPx * CLICK_PX);
    if (tool === 'distance' && pts.length >= 2) {
      const s: Shape = { kind: 'distance', ring: pts };
      setDone(s);
      onShape(s);
    } else if ((tool === 'area' || tool === 'volume') && pts.length >= 3) {
      const s: Shape = { kind: tool, ring: pts };
      setDone(s);
      onShape(s);
    }
    setDraft([]);
  };

  const onPointerDown = (e: RPointerEvent) => {
    if (e.button !== 0) return;
    (e.target as Element).setPointerCapture(e.pointerId);
    const { px, py } = local(e);
    drag.current = { px, py, view, moved: false };
  };
  const onPointerMove = (e: RPointerEvent) => {
    const { px, py } = local(e);
    setHover(toWorld(px, py));
    const d = drag.current;
    if (!d) return;
    const dx = px - d.px;
    const dy = py - d.py;
    if (!d.moved && Math.hypot(dx, dy) < CLICK_PX) return;
    d.moved = true;
    onView({ ...d.view, cx: d.view.cx - dx * d.view.mPerPx, cy: d.view.cy + dy * d.view.mPerPx });
  };
  const onPointerUp = () => {
    const d = drag.current;
    drag.current = null;
    if (!d || d.moved) return;
    const { x, y } = toWorld(d.px, d.py);
    if (tool === 'section') {
      const s: Shape = { kind: 'section', x, y };
      setDone(s);
      onShape(s);
    } else if (tool !== 'pan') {
      if (draft.length >= 3 && tool !== 'distance' && Math.hypot(x - draft[0][0], y - draft[0][1]) < view.mPerPx * 8) finish(draft);
      else setDraft([...draft, [x, y]]);
    }
  };
  const onWheel = (e: React.WheelEvent) => {
    const { px, py } = local(e);
    const w = toWorld(px, py);
    const mPerPx = Math.min(MAX_M, Math.max(MIN_M, view.mPerPx * Math.exp(e.deltaY * 0.0015)));
    onView({ mPerPx, cx: w.x - (px - size.w / 2) * mPerPx, cy: w.y + (py - size.h / 2) * mPerPx });
  };
  useEffect(() => {
    // React's wheel listener is passive; stop the page from scrolling under the map.
    const el = wrapRef.current!;
    const stop = (e: WheelEvent) => e.preventDefault();
    el.addEventListener('wheel', stop, { passive: false });
    return () => el.removeEventListener('wheel', stop);
  }, []);
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Escape') setDraft([]);
    if (e.key === 'Enter' && draft.length) finish(draft);
    const step = 80 * view.mPerPx;
    const pan: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] };
    if (pan[e.key]) {
      e.preventDefault();
      onView({ ...view, cx: view.cx + pan[e.key][0], cy: view.cy + pan[e.key][1] });
    }
    if (e.key === '+' || e.key === '-') onView({ ...view, mPerPx: Math.min(MAX_M, Math.max(MIN_M, view.mPerPx * (e.key === '+' ? 0.7 : 1.4))) });
  };

  // --- vector overlay (SVG in world metres) --------------------------------------------------------------
  const m = view.mPerPx;
  const tf = `matrix(${1 / m} 0 0 ${-1 / m} ${size.w / 2 - view.cx / m} ${size.h / 2 + view.cy / m})`;
  const pts = (r: Ring | [number, number, number][]) => r.map((p) => `${p[0]},${p[1]}`).join(' ');
  const axis = bundle.design.axis;
  // Labels at round stations, denser when zoomed in.
  const every = m < 0.5 ? 50 : m < 1.5 ? 100 : 200;
  const ticks = useMemo(() => {
    const out: [number, [number, number, number]][] = [];
    for (let k = 0, i = 0; k * every <= axis[axis.length - 1][2]; k++) {
      while (i < axis.length - 1 && axis[i][2] < k * every) i++;
      out.push([k * every, axis[i]]);
    }
    return out;
  }, [axis, every]);
  const hl = highlight ? axis.filter((p) => p[2] >= highlight.from && p[2] <= highlight.to) : [];
  const scale = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000].find((l) => l / m >= 80) ?? 2000;
  const at = hover && stationOf(axis, hover.x, hover.y);
  const live = draft.length && hover ? [...draft, [hover.x, hover.y] as [number, number]] : draft;

  return (
    <div
      ref={wrapRef}
      className={`sitemap tool-${tool}`}
      tabIndex={0}
      role="application"
      aria-label="Site map"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerLeave={() => setHover(null)}
      onDoubleClick={() => draft.length && finish(draft)}
      onWheel={onWheel}
      onKeyDown={onKeyDown}
    >
      <canvas ref={canvasRef} className="sitemap-canvas" style={{ width: size.w, height: size.h }} />
      <svg className="sitemap-vectors" width={size.w} height={size.h} aria-hidden>
        <g transform={tf}>
          {layers.design && (
            <>
              {bundle.design.outlineEp.map((r, i) => <polygon key={`ep${i}`} points={pts(r)} className="sm-ep" />)}
              {bundle.design.outlineOkd.map((r, i) => <polygon key={`okd${i}`} points={pts(r)} className="sm-okd" />)}
              <polyline points={pts(axis)} className="sm-axis" />
            </>
          )}
          {hl.length > 1 && <polyline points={pts(hl)} className="sm-highlight" />}
          {done?.kind === 'section' && <circle cx={done.x} cy={done.y} r={4 * m} className="sm-point" />}
          {done && done.kind !== 'section' && (done.kind === 'distance'
            ? <polyline points={pts(done.ring)} className="sm-shape" />
            : <polygon points={pts(done.ring)} className="sm-shape" />)}
          {live.length > 0 && <polyline points={pts(live)} className="sm-draft" />}
        </g>
        {layers.design && ticks.map(([s, p]) => (
          <text key={s} className="sm-station" x={(p[0] - view.cx) / m + size.w / 2 + 6} y={(view.cy - p[1]) / m + size.h / 2}>
            {fmtStation(s)}
          </text>
        ))}
      </svg>
      {swipe && (
        <div
          className="sitemap-swipe"
          style={{ left: `${swipe.x * 100}%` }}
          role="slider"
          tabIndex={0}
          aria-label="Compare flights"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(swipe.x * 100)}
          onPointerDown={(e) => {
            e.stopPropagation();
            (e.target as Element).setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (!(e.target as Element).hasPointerCapture(e.pointerId)) return;
            e.stopPropagation();
            onSwipe(Math.min(0.98, Math.max(0.02, local(e).px / size.w)));
          }}
          onPointerUp={(e) => e.stopPropagation()}
          onKeyDown={(e) => {
            if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
              e.stopPropagation();
              onSwipe(Math.min(0.98, Math.max(0.02, swipe.x + (e.key === 'ArrowLeft' ? -0.05 : 0.05))));
            }
          }}
        >
          <span className="sitemap-swipe-label a">{swipe.a}</span>
          <span className="sitemap-swipe-label b">{swipe.b}</span>
        </div>
      )}
      <div className="sitemap-readout" aria-live="off">
        {hover ? (
          <>
            E {hover.x.toFixed(1)} · N {hover.y.toFixed(1)}
            {at?.onAxis && ` · ${fmtStation(at.station)} · ${Math.abs(at.offset).toFixed(1)} m ${at.offset >= 0 ? 'L' : 'R'}`}
          </>
        ) : (
          'EPSG:25832'
        )}
      </div>
      <div className="sitemap-scale" aria-hidden>
        <span style={{ width: scale / m }} />
        {scale >= 1000 ? `${scale / 1000} km` : `${scale} m`}
      </div>
    </div>
  );
}
