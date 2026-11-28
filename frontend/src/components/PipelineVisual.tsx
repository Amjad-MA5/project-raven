/**
 * A schematic top view of a road corridor that changes with each processing step: points arrive,
 * two flights line up, vegetation and vehicles disappear, elements are found, layers are coloured,
 * sections are measured, matched and checked. Illustrative only; it is not drawn from the data.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { formatStation } from '../lib/numbers.ts';
import { useThemeVersion } from '../theme.ts';

interface Props {
  stage: number;
  fraction: number;
}

type Kind = 'road' | 'shoulder' | 'veg' | 'vehicle';
interface Pt { x: number; y: number; t: number; kind: Kind }
interface Scene {
  w: number;
  h: number;
  ground: Pt[];
  clutter: Pt[];
  elements: { x: number; y: number; t: number; big: boolean }[];
  curbs: { x: number; y: number; t: number }[][];
  sections: { x: number; y: number; nx: number; ny: number; t: number }[];
  road: number;
  at: (t: number, offset: number) => { x: number; y: number };
}

const SECTIONS = 14;
const FINISHED_UNTIL = 0.69;
const BASE_UNTIL = 0.8;
const FLAGGED = [4, 7, 9];

function random(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let r = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function buildScene(w: number, h: number): Scene {
  const rnd = random(158);
  const p = [
    [0.09 * w, 0.26 * h],
    [0.4 * w, -0.06 * h],
    [0.52 * w, 1.06 * h],
    [0.91 * w, 0.7 * h],
  ];
  const point = (t: number) => {
    const u = 1 - t;
    return [
      u * u * u * p[0][0] + 3 * u * u * t * p[1][0] + 3 * u * t * t * p[2][0] + t * t * t * p[3][0],
      u * u * u * p[0][1] + 3 * u * u * t * p[1][1] + 3 * u * t * t * p[2][1] + t * t * t * p[3][1],
    ];
  };
  const normal = (t: number) => {
    const u = 1 - t;
    const dx = 3 * u * u * (p[1][0] - p[0][0]) + 6 * u * t * (p[2][0] - p[1][0]) + 3 * t * t * (p[3][0] - p[2][0]);
    const dy = 3 * u * u * (p[1][1] - p[0][1]) + 6 * u * t * (p[2][1] - p[1][1]) + 3 * t * t * (p[3][1] - p[2][1]);
    const len = Math.hypot(dx, dy) || 1;
    return [-dy / len, dx / len];
  };
  const at = (t: number, offset: number) => {
    const [x, y] = point(t);
    const [nx, ny] = normal(t);
    return { x: x + nx * offset, y: y + ny * offset };
  };
  const road = Math.max(8, h * 0.045);
  const corridor = road * 2.6;

  const ground: Pt[] = [];
  for (let i = 0; i < 2400; i++) {
    const t = rnd();
    const o = (rnd() * 2 - 1) * corridor;
    ground.push({ ...at(t, o), t, kind: Math.abs(o) < road ? 'road' : 'shoulder' });
  }
  const clutter: Pt[] = [];
  for (let c = 0; c < 11; c++) {
    const t = 0.04 + rnd() * 0.92;
    const side = rnd() < 0.5 ? -1 : 1;
    const centre = at(t, side * (corridor + 6 + rnd() * 26));
    for (let i = 0; i < 42; i++) {
      const a = rnd() * Math.PI * 2;
      const r = Math.sqrt(rnd()) * 11;
      clutter.push({ x: centre.x + Math.cos(a) * r, y: centre.y + Math.sin(a) * r, t, kind: 'veg' });
    }
  }
  for (let v = 0; v < 6; v++) {
    const t = 0.12 + v * 0.14 + rnd() * 0.04;
    for (let i = 0; i < 22; i++) {
      const along = (rnd() - 0.5) * 0.012;
      clutter.push({ ...at(t + along, (rnd() - 0.5) * road * 0.6), t, kind: 'vehicle' });
    }
  }
  const elements = [];
  for (let i = 0; i < 12; i++) {
    const t = (i + 0.5) / 12;
    elements.push({ ...at(t, road * 0.15), t, big: true });
  }
  for (let i = 0; i < 10; i++) {
    const t = (i + 0.25) / 10;
    elements.push({ ...at(t, (i % 2 ? 1 : -1) * road * 0.92), t, big: false });
  }
  elements.sort((a, b) => a.t - b.t);
  const curbs = [-1, 1].map((side) => {
    const line = [];
    for (let i = 0; i <= 120; i++) {
      const t = (i / 120) * FINISHED_UNTIL;
      line.push({ ...at(t, side * road), t });
    }
    return line;
  });
  const sections = [];
  for (let i = 0; i <= SECTIONS; i++) {
    const t = i / SECTIONS;
    const c = at(t, 0);
    const n = at(t, 1);
    sections.push({ x: c.x, y: c.y, nx: n.x - c.x, ny: n.y - c.y, t });
  }
  return { w, h, ground, clutter, elements, curbs, sections, road, at };
}

const easeInOut = (x: number) => (x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2);

export function PipelineVisual({ stage, fraction }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(0);
  const reduced = useMemo(() => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false, []);
  // The drawing reads the palette from CSS, so it redraws when the theme changes.
  const themeVersion = useThemeVersion();

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => setWidth(Math.round(entry.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const height = Math.round(Math.min(420, Math.max(220, width * 0.58)));
  const scene = useMemo(() => (width > 0 ? buildScene(width, height) : null), [width, height]);

  useEffect(() => {
    const c = canvas.current;
    if (!c || !scene) return;
    const dpr = window.devicePixelRatio || 1;
    if (c.width !== scene.w * dpr || c.height !== scene.h * dpr) {
      c.width = scene.w * dpr;
      c.height = scene.h * dpr;
    }
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, scene.w, scene.h);

    const css = getComputedStyle(c);
    const color = (name: string) => css.getPropertyValue(name).trim() || '#888';
    const f = reduced ? 1 : fraction;
    const ink = color('--ink-3');
    const light = color('--previous');

    // How far each step has got: 0 before it starts, 1 once it is done.
    const step = (i: number) => (stage > i ? 1 : stage === i ? f : 0);
    const appear = step(0);
    // The previous flight holds its offset for the first part of the step, then slides into place.
    const shift = (1 - easeInOut(Math.min(1, Math.max(0, (step(1) - 0.15) / 0.75)))) * Math.max(14, scene.road * 1.6);
    const clutterAlpha = 1 - step(2);
    const found = step(3);
    const layered = step(4);
    const measured = step(5);
    const matched = step(6);
    const checked = step(7);

    const layerColor = (t: number) =>
      t < FINISHED_UNTIL ? color('--layer-finished') : t < BASE_UNTIL ? color('--layer-base') : color('--layer-earth');

    const visibleCount = Math.floor(scene.ground.length * appear);
    for (let i = 0; i < visibleCount; i++) {
      const p = scene.ground[i];
      const coloured = p.kind === 'road' && layered > 0 && p.t <= layered;
      ctx.fillStyle = coloured ? layerColor(p.t) : p.kind === 'road' ? ink : light;
      const size = coloured ? 2.6 : 1.7;
      ctx.fillRect(p.x, p.y, size, size);
    }
    // Previous flight, drawn over the current one and offset until it is lined up.
    if (shift > 0.3 && step(1) < 1) {
      ctx.globalAlpha = 0.7;
      ctx.fillStyle = color('--info');
      for (let i = 0; i < visibleCount; i += 2) {
        const p = scene.ground[i];
        ctx.fillRect(p.x + shift, p.y - shift * 0.7, 1.8, 1.8);
      }
      ctx.globalAlpha = 1;
    }
    if (clutterAlpha > 0) {
      const shown = Math.floor(scene.clutter.length * appear);
      for (let i = 0; i < shown; i++) {
        const p = scene.clutter[i];
        ctx.globalAlpha = clutterAlpha;
        ctx.fillStyle = p.kind === 'veg' ? color('--veg') : color('--vehicle');
        ctx.fillRect(p.x, p.y, 2, 2);
      }
      ctx.globalAlpha = 1;
    }

    if (found > 0) {
      ctx.strokeStyle = color('--accent');
      ctx.lineWidth = 2;
      for (const line of scene.curbs) {
        ctx.beginPath();
        line.filter((q) => q.t <= found * FINISHED_UNTIL + 0.001).forEach((q, i) => (i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y)));
        ctx.stroke();
      }
      const n = Math.floor(scene.elements.length * found);
      for (let i = 0; i < n; i++) {
        const e = scene.elements[i];
        ctx.beginPath();
        ctx.arc(e.x, e.y, e.big ? 5.5 : 4, 0, Math.PI * 2);
        ctx.fillStyle = color('--surface');
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = color('--accent');
        ctx.stroke();
      }
    }

    if (measured > 0) {
      ctx.strokeStyle = color('--ink');
      ctx.fillStyle = color('--ink-2');
      ctx.lineWidth = 1.5;
      ctx.font = `10px ${css.getPropertyValue('--font-mono').trim() || 'monospace'}`;
      ctx.textAlign = 'center';
      const len = scene.road * 1.9;
      for (const s of scene.sections) {
        if (s.t > measured + 0.001) break;
        ctx.beginPath();
        ctx.moveTo(s.x - s.nx * len, s.y - s.ny * len);
        ctx.lineTo(s.x + s.nx * len, s.y + s.ny * len);
        ctx.stroke();
        const index = Math.round(s.t * SECTIONS);
        if (index % 2 === 0) {
          const lx = Math.min(scene.w - 22, Math.max(22, s.x - s.nx * (len + 10)));
          const ly = Math.min(scene.h - 4, Math.max(10, s.y - s.ny * (len + 10) + 3));
          ctx.fillText(formatStation(index * 200), lx, ly);
        }
      }
    }

    if (matched > 0) {
      for (let i = 0; i < SECTIONS; i++) {
        const t = (i + 0.5) / SECTIONS;
        if (t > matched) break;
        const c = scene.at(t, scene.road * 2.1);
        ctx.beginPath();
        ctx.arc(c.x, c.y, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = color('--ok');
        ctx.fill();
      }
    }

    if (checked > 0) {
      // Flagged sections: warning-coloured edges and a "!" marker, one after the other.
      const warning = color('--warning');
      const shown = FLAGGED.slice(0, Math.ceil(FLAGGED.length * checked));
      ctx.lineWidth = 3;
      ctx.strokeStyle = warning;
      for (const i of shown) {
        for (const side of [-1, 1]) {
          ctx.beginPath();
          for (let k = 0; k <= 12; k++) {
            const q = scene.at((i + k / 12) / SECTIONS, side * scene.road * 1.45);
            if (k) ctx.lineTo(q.x, q.y);
            else ctx.moveTo(q.x, q.y);
          }
          ctx.stroke();
        }
        const m = scene.at((i + 0.5) / SECTIONS, -scene.road * 2.6);
        ctx.beginPath();
        ctx.arc(m.x, m.y, 8, 0, Math.PI * 2);
        ctx.fillStyle = warning;
        ctx.fill();
        ctx.fillStyle = color('--surface');
        ctx.font = `bold 11px ${css.getPropertyValue('--font-sans').trim() || 'sans-serif'}`;
        ctx.textAlign = 'center';
        ctx.fillText('!', m.x, m.y + 4);
      }
    }
  }, [scene, stage, fraction, reduced, themeVersion]);

  return (
    <div ref={wrap} className="visual-canvas">
      <canvas ref={canvas} style={{ width: '100%', height }} role="img" aria-hidden />
    </div>
  );
}
