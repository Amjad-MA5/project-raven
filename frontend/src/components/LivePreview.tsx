/**
 * The real site as the processing server reads it, redrawn from each live preview: shaded ground
 * height, cut and fill against the first flight, the design outline and centre line, machines found
 * and the 200 m sections. Sized like PipelineVisual, whose place it takes during a server run.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { useI18n } from '../i18n.ts';
import type { SitePreview } from '../lib/backend.ts';
import { useThemeVersion } from '../theme.ts';

interface Props {
  preview: SitePreview;
  stage: number;
  fraction: number;
}

/** Stage whose progress fades in the cut and fill (STAGES index of 'design'). */
const DESIGN_STAGE = 4;
const PAD = 12;

export function LivePreview({ preview, stage, fraction }: Props) {
  const { t } = useI18n();
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(0);
  const reduced = useMemo(() => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false, []);
  const themeVersion = useThemeVersion();

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => setWidth(Math.round(entry.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const height = Math.round(Math.min(420, Math.max(220, width * 0.58)));

  useEffect(() => {
    const c = canvas.current;
    if (!c || width <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    if (c.width !== width * dpr || c.height !== height * dpr) {
      c.width = width * dpr;
      c.height = height * dpr;
    }
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const css = getComputedStyle(c);
    const color = (name: string) => css.getPropertyValue(name).trim() || '#888';
    // The canvas normalises any CSS colour to #rrggbb, which gives the channels for the pixel loop.
    const rgb = (name: string) => {
      ctx.fillStyle = '#888888';
      ctx.fillStyle = color(name);
      const hex = /^#([0-9a-f]{6})$/i.exec(ctx.fillStyle)?.[1] ?? '888888';
      return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
    };

    // Fit the grid into the canvas keeping its aspect; world y grows north, canvas y grows down.
    const { x0, y0, cell, w, h } = preview.grid;
    const s = Math.min((width - 2 * PAD) / (w * cell || 1), (height - 2 * PAD) / (h * cell || 1));
    const ox = (width - w * cell * s) / 2;
    const oy = (height - h * cell * s) / 2;
    const px = (x: number, y: number): [number, number] => [ox + (x - x0) * s, oy + (y0 - y) * s];

    const { z, dz } = preview;
    if ((z || dz) && w > 0 && h > 0) {
      const img = new ImageData(w, h);
      const low = rgb('--veg');
      const high = rgb('--layer-earth');
      const cut = rgb('--info');
      const fill = rgb('--critical');
      const [lo, hi] = preview.zRange ?? [0, 1];
      const fade = reduced || stage !== DESIGN_STAGE ? 1 : fraction;
      const at = (i: number, fallback: number) => (z && Number.isFinite(z[i]) ? z[i] : fallback);
      // Light from the north-west, 45° up.
      const [lx, ly, lz] = [-0.5, 0.5, Math.SQRT1_2];
      for (let r = 0; r < h; r++) {
        for (let q = 0; q < w; q++) {
          const i = r * w + q;
          const o = i * 4;
          let a = 0;
          let col = [0, 0, 0];
          const zi = z?.[i];
          if (zi !== undefined && Number.isFinite(zi)) {
            const gx = (at(q < w - 1 ? i + 1 : i, zi) - at(q > 0 ? i - 1 : i, zi)) / (2 * cell);
            const gy = (at(r > 0 ? i - w : i, zi) - at(r < h - 1 ? i + w : i, zi)) / (2 * cell);
            const shade = Math.max(0, (-gx * lx - gy * ly + lz) / Math.hypot(gx, gy, 1));
            const k = Math.min(1, Math.max(0, (zi - lo) / (hi - lo || 1)));
            const light = 0.45 + 0.75 * shade;
            col = low.map((v, j) => Math.min(255, (v + (high[j] - v) * k) * light));
            a = 1;
          }
          const d = dz?.[i];
          if (d !== undefined && Math.abs(d) > 0.1) {
            const da = (Math.min(2, Math.abs(d)) / 2) * 0.85 * fade;
            const dc = d < 0 ? cut : fill;
            const outA = da + a * (1 - da);
            col = col.map((v, j) => (dc[j] * da + v * a * (1 - da)) / (outA || 1));
            a = outA;
          }
          img.data[o] = col[0];
          img.data[o + 1] = col[1];
          img.data[o + 2] = col[2];
          img.data[o + 3] = a * 255;
        }
      }
      const off = document.createElement('canvas');
      off.width = w;
      off.height = h;
      off.getContext('2d')?.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, ox, oy, w * cell * s, h * cell * s);
    }

    const line = (pts: [number, number][], close = false) => {
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(...px(x, y)) : ctx.moveTo(...px(x, y))));
      if (close) ctx.closePath();
      ctx.stroke();
    };
    ctx.lineJoin = 'round';
    if (preview.outline) {
      ctx.strokeStyle = color('--ink');
      ctx.lineWidth = 1.5;
      for (const ring of preview.outline) line(ring, true);
    }
    if (preview.axis) {
      ctx.strokeStyle = color('--accent');
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      line(preview.axis);
      ctx.setLineDash([]);
    }
    if (preview.machines) {
      ctx.strokeStyle = color('--vehicle');
      ctx.fillStyle = color('--surface');
      ctx.lineWidth = 2;
      for (const [x, y] of preview.machines) {
        ctx.beginPath();
        ctx.arc(...px(x, y), 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }
    const ticks = preview.ticks;
    if (ticks?.length) {
      // Direction along the road at a tick: from the nearest axis vertex's neighbours (or the ticks').
      const path: [number, number][] = preview.axis && preview.axis.length > 1 ? preview.axis : ticks.map(([x, y]) => [x, y]);
      const surface = color('--surface');
      ctx.font = `10px ${css.getPropertyValue('--font-mono').trim() || 'monospace'}`;
      ctx.textAlign = 'center';
      ctx.lineWidth = 1.5;
      for (const [x, y, label] of ticks) {
        let k = 0;
        path.forEach(([qx, qy], i) => {
          if (Math.hypot(qx - x, qy - y) < Math.hypot(path[k][0] - x, path[k][1] - y)) k = i;
        });
        const a = path[Math.max(0, k - 1)];
        const b = path[Math.min(path.length - 1, k + 1)];
        const [cx, cy] = px(x, y);
        const [ax, ay] = px(a[0], a[1]);
        const [bx, by] = px(b[0], b[1]);
        const len = Math.hypot(bx - ax, by - ay);
        const [nx, ny] = len > 0 ? [-(by - ay) / len, (bx - ax) / len] : [0, 1];
        ctx.strokeStyle = color('--ink');
        ctx.beginPath();
        ctx.moveTo(cx - nx * 8, cy - ny * 8);
        ctx.lineTo(cx + nx * 8, cy + ny * 8);
        ctx.stroke();
        const tx = Math.min(width - 22, Math.max(22, cx + nx * 18));
        const ty = Math.min(height - 4, Math.max(10, cy + ny * 18 + 3));
        ctx.strokeStyle = surface;
        ctx.lineWidth = 3;
        ctx.strokeText(label, tx, ty);
        ctx.fillStyle = color('--ink-2');
        ctx.fillText(label, tx, ty);
        ctx.lineWidth = 1.5;
      }
    }
  }, [preview, width, height, stage, fraction, reduced, themeVersion]);

  return (
    <div ref={wrap} className="visual-canvas">
      <canvas ref={canvas} style={{ width: '100%', height }} role="img" aria-label={t('liveLabel')} />
    </div>
  );
}
