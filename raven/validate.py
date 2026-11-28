"""Accuracy checks of the P1 engine on the real data (seed of P4).

1. noise      – height noise between flights on stable hard ground, and how it averages out with area size
2. in_design  – paved road that was already finished in both flights: should not change
3. finished   – as-built asphalt vs design OKD (datum / design-version agreement)
4. injection  – synthetic heaps / trenches / trucks injected into the real surfaces: are they recovered?
5. sensitivity– key totals under alternative method choices (statistic, masks, fill, bias, grid size)
"""
from __future__ import annotations

import copy
import json
import logging
import time
from pathlib import Path

import numpy as np

from raven.config import Config
from raven.engine import flags
from raven.engine.align import nmad, stable_mask, vertical_bias
from raven.engine.layers import build_model, classify, layer_cake, road_state_names
from raven.engine.quantities import interval
from raven.engine.surface import clean_surface
from raven.grid import Grid
from raven.ingest import design as design_io
from raven.ingest import pointcloud as pc_io

log = logging.getLogger(__name__)
KEYS = {"Earthworks fill (below design subgrade)": "fill_m3", "Earthworks cut – total": "cut_m3",
        "Asphalt placed": "asphalt_m3", "Unbound base placed": "base_m3",
        "Topsoil / shoulder material placed (sides)": "topsoil_m3", "Material placed ABOVE design surface": "above_design_m3",
        "Road area finished to design surface": "finished_m2", "Road area brought to subgrade (Planum)": "planum_m2"}


class Ctx:
    """everything one configuration needs: grid, model, raw flights, cleaned surfaces, bridge, stable mask"""

    def __init__(self, cfg: Config, stat: str = "zmean"):
        from raven.pipeline import ingest
        ingest(cfg)
        self.cfg, self.grid = cfg, Grid.from_config(cfg)
        self.model = build_model(design_io.load_design(cfg, self.grid), cfg)
        self.raw = {d: pc_io.load_flight(cfg, self.grid, d) for d in cfg.dates}
        if stat != "zmean":
            for f in self.raw.values():
                f["zmean"] = f[stat]
        self.S = {d: clean_surface(f, self.grid, cfg) for d, f in self.raw.items()}
        self.bridge = flags.bridge_mask(self.model, self.grid, cfg, latest=self.S[cfg.dates[-1]])
        self.stable = stable_mask(self.model.work_area | self.bridge, self.grid, cfg)
        self.bias = {(A, B): vertical_bias(self.S[A], self.S[B], self.stable, self.grid, cfg) for A, B in cfg.intervals()}

    def totals(self, A, B, zero_bias=False) -> dict:
        bias = dict(self.bias[(A, B)]); bias["bias_m"] = 0.0 if zero_bias else bias["bias_m"]
        items, _ = interval(self.S[A], self.S[B], bias, self.model, self.bridge, self.grid, self.cfg)
        return {KEYS[i["item"]]: i["value"] for i in items if i["item"] in KEYS}

    def net(self, SA, SB, A, B) -> np.ndarray:
        """net height change per cell as the engine partitions it (sum of all components)"""
        zA = SA.z; zB = SB.z - self.bias[(A, B)]["bias_m"]
        ok = self.model.work_area & ~self.bridge & np.isfinite(zA) & np.isfinite(zB)
        c = layer_cake(np.where(ok, zA, np.nan), np.where(ok, zB, np.nan), self.model)
        z = np.nan_to_num   # components are NaN outside their own domain (road layers on sides, topsoil on road)
        n = z(c["earthworks"]) + z(c["topsoil"]) + z(c["above_design"]) - z(c["excavation_above_subgrade"])
        for b in self.model.bands:
            n = n + z(c[b.name])
        return np.where(ok, n, 0.0)


# ------------------------------------------------------------------ 1 + 2: noise and its spatial scale
def block_sigma(res: np.ndarray, mask: np.ndarray, grid: Grid, scales=(0.5, 2, 5, 10, 25, 50, 100, 200)) -> list:
    """robust std of the mean residual over square blocks of side L (needs >= 50 % coverage)"""
    out = []
    r = np.where(mask, res, 0.0); m = mask.astype(np.float64)
    for L in scales:
        k = grid.cells(L)
        H, W = (r.shape[0] // k) * k, (r.shape[1] // k) * k
        s = r[:H, :W].reshape(H // k, k, W // k, k).sum((1, 3))
        n = m[:H, :W].reshape(H // k, k, W // k, k).sum((1, 3))
        sel = n >= 0.5 * k * k
        means = s[sel] / n[sel]
        out.append(dict(L_m=L, blocks=int(sel.sum()), nmad_cm=round(100 * nmad(means), 2) if means.size else None,
                        p95_abs_cm=round(100 * float(np.percentile(np.abs(means - np.median(means)), 95)), 2) if sel.any() else None))
    return out


def noise(ctx: Ctx) -> dict:
    a, g, out = ctx.cfg["alignment"], ctx.grid, {}
    for (A, B), bias in ctx.bias.items():
        SA, SB = ctx.S[A], ctx.S[B]
        dz = SB.z_raw - SA.z_raw - bias["bias_m"]
        hard = ctx.stable & np.isfinite(dz) & (np.abs(SB.z_raw - SA.z_raw) < a["max_abs_dz"])
        for s in (SA, SB):
            hard &= (s.roughness < a["hard_roughness_max"]) & (s.slope < a["hard_slope_max"]) & ~s.rough
        out[f"{A}->{B}"] = dict(bias_cm=round(100 * bias["bias_m"], 2), cells=int(hard.sum()),
                                block_200m_spread_cm=round(100 * bias["block_median_spread_m"], 2) if bias["n_blocks"] else None,
                                block_200m_iqr_cm=round(100 * bias["block_median_iqr_m"], 2) if bias["block_median_iqr_m"] is not None else None,
                                by_scale=block_sigma(dz, hard, g))
    return out


def in_design_stability(ctx: Ctx) -> dict:
    """road cells already finished (within tolerance of OKD) in both flights of an interval"""
    names = road_state_names(ctx.model); fin = names.index("finished"); out = {}
    for (A, B), bias in ctx.bias.items():
        zA, zB = ctx.S[A].z, ctx.S[B].z - bias["bias_m"]
        ok = ctx.model.road & ~ctx.bridge & np.isfinite(zA) & np.isfinite(zB) & ~ctx.S[A].rough & ~ctx.S[B].rough
        both = ok & (classify(np.where(ok, zA, np.nan), ctx.model) == fin) & (classify(np.where(ok, zB, np.nan), ctx.model) == fin)
        d = (zB - zA)[both]
        out[f"{A}->{B}"] = dict(area_m2=round(float(both.sum() * ctx.grid.cell_area)),
                                median_cm=round(100 * float(np.median(d)), 2) if d.size else None,
                                nmad_cm=round(100 * nmad(d), 2) if d.size else None,
                                by_scale=block_sigma(zB - zA, both, ctx.grid, scales=(0.5, 5, 10, 25, 50)) if d.size else [])
    return out


def finished_vs_design(ctx: Ctx) -> dict:
    """as-built minus design OKD on road cells near the design surface in the last flight"""
    d = ctx.cfg.dates[-1]
    z = ctx.S[d].z
    ok = ctx.model.road & ~ctx.bridge & np.isfinite(z) & ~ctx.S[d].rough
    r = (z - ctx.model.okd)[ok]
    near = r[np.abs(r) < 0.15]
    return dict(flight=d, cells_near_okd=int(near.size), area_m2=round(float(near.size * ctx.grid.cell_area)),
                median_cm=round(100 * float(np.median(near)), 2), nmad_cm=round(100 * nmad(near), 2),
                percentiles_cm={p: round(100 * float(np.percentile(near, p)), 1) for p in (5, 25, 50, 75, 95)},
                hist_cm=np.histogram(near * 100, bins=np.arange(-15, 15.5, 1))[0].tolist())


# ------------------------------------------------------------------ 4: injection
def _shape(kind: str, res: float):
    """returns (height grid [m] around the centre, true volume m³, expected recovered fraction)"""
    if kind == "pad_100m3":          # 20 x 20 m, 25 cm – thin layer, e.g. base course patch
        n = int(20 / res); h = np.full((n, n), 0.25); return h, 100.0, 1.0
    if kind == "trench_-150m3":     # 30 x 5 m, 1 m deep – excavation
        h = -np.ones((int(5 / res), int(30 / res))); return h, -150.0, 1.0
    if kind == "flat_heap":          # cone r 10 m, h 3 m
        R, H = 10.0, 3.0
    elif kind == "steep_heap":       # cone r 6 m, h 4.2 m (angle of repose ~35°) – real stockpile shape
        R, H = 6.0, 4.2
    elif kind == "truck":            # 10 x 2.5 x 3.5 m box – must be REMOVED by the masks
        h = np.full((int(2.5 / res), int(10 / res)), 3.5); return h, 0.0, 0.0
    n = int(np.ceil(R / res)); y, x = np.mgrid[-n:n + 1, -n:n + 1] * res
    h = np.clip(H * (1 - np.hypot(x, y) / R), 0, None)
    return h, float(h.sum() * res * res), 1.0


def injection(ctx: Ctx, kinds=("pad_100m3", "trench_-150m3", "flat_heap", "steep_heap", "truck"), n_sites=25, seed=0) -> dict:
    A, B = ctx.cfg.intervals()[-1]
    g, rng = ctx.grid, np.random.default_rng(seed)
    base_net = ctx.net(ctx.S[A], ctx.S[B], A, B)
    ok = ctx.model.work_area & ~ctx.bridge & np.isfinite(ctx.S[A].z) & np.isfinite(ctx.S[B].z)
    # candidate sites: interior of the work area (20 m from its edge), far apart
    from scipy import ndimage
    inner = ndimage.binary_erosion(ok, iterations=g.cells(20))
    rr, cc = np.nonzero(inner)
    sites = []
    for i in rng.permutation(rr.size):
        r, c = rr[i], cc[i]
        if all((r - a) ** 2 + (c - b) ** 2 > g.cells(80) ** 2 for a, b in sites):
            sites.append((r, c))
        if len(sites) == n_sites:
            break
    out = {}
    for kind in kinds:
        h, vol, expect = _shape(kind, g.res)
        f = {k: v.copy() for k, v in ctx.raw[B].items()}
        foot = []
        for r, c in sites:
            r0, c0 = r - h.shape[0] // 2, c - h.shape[1] // 2
            sl = (slice(r0, r0 + h.shape[0]), slice(c0, c0 + h.shape[1]))
            for k in ("zmean", "zmin", "zmax"):
                f[k][sl] += h.astype(np.float32)
            # within-cell spread on slopes: top/bottom of the cell move by half a cell of slope
            gy, gx = np.gradient(h, g.res); sp = np.hypot(gx, gy) * g.res / 2
            f["zmin"][sl] -= sp.astype(np.float32); f["zmax"][sl] += sp.astype(np.float32)
            foot.append(sl)
        SB = clean_surface(f, g, ctx.cfg)
        d = ctx.net(ctx.S[A], SB, A, B) - base_net
        rec = []
        for sl in foot:
            pad = g.cells(15)
            big = (slice(max(sl[0].start - pad, 0), sl[0].stop + pad), slice(max(sl[1].start - pad, 0), sl[1].stop + pad))
            rec.append(float(d[big].sum() * g.cell_area))
        rec = np.array(rec)
        out[kind] = dict(true_m3=round(vol, 1), expected_fraction=expect, sites=len(rec),
                         recovered_median_m3=round(float(np.median(rec)), 1),
                         recovered_p05_p95_m3=[round(float(np.percentile(rec, 5)), 1), round(float(np.percentile(rec, 95)), 1)],
                         ratio_median=round(float(np.median(rec) / vol), 3) if vol else None,
                         masked_cells_share=round(float(np.mean([SB.rough[s].mean() for s in foot])), 3))
        log.info("injection %s: true %.0f, recovered median %.1f", kind, vol, np.median(rec))
    return out


# ------------------------------------------------------------------ 5: sensitivity
def _variant_cfg(cfg: Config, **changes) -> Config:
    raw = copy.deepcopy(cfg.raw)
    for path, v in changes.items():
        d = raw; keys = path.split("__")
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = v
    return Config(raw, cfg.root)


def sensitivity(cfg: Config, base: Ctx, coarse: bool = True) -> dict:
    variants = {"baseline": None,
                "no vertical bias correction": "zero_bias",
                "cell statistic = lowest point (zmin)": dict(stat="zmin"),
                "roughness mask 0.10 m": dict(masks__roughness_max=0.10),
                "roughness mask 0.25 m": dict(masks__roughness_max=0.25),
                "mound exception off": dict(masks__mound_max_grade=None),
                "tall-object mask off": dict(masks__tall_object_min_height_m=1e3),
                "tall-object mask 4 m": dict(masks__tall_object_min_height_m=4.0),
                "fill distance 2 m": dict(masks__fill_max_distance_m=2.0),
                "fill distance 10 m": dict(masks__fill_max_distance_m=10.0)}
    if coarse:
        variants["grid 1.0 m (instead of 0.5 m)"] = dict(grid__res=1.0, paths__derived=cfg["paths"]["derived"] + "_r1.0")
    out = {}
    for name, ch in variants.items():
        t0 = time.time()
        if ch is None or ch == "zero_bias":
            ctx = base
        else:
            stat = ch.pop("stat", "zmean") if isinstance(ch, dict) else "zmean"
            ctx = Ctx(_variant_cfg(cfg, **ch), stat=stat)
        out[name] = {f"{A}->{B}": ctx.totals(A, B, zero_bias=ch == "zero_bias") for A, B in cfg.intervals()}
        log.info("variant %-40s %.0fs", name, time.time() - t0)
    return out


# ------------------------------------------------------------------ report
def run(cfg: Config, out_dir: Path, coarse: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = Ctx(cfg)
    rep = dict(noise=noise(ctx), in_design=in_design_stability(ctx), finished_vs_design=finished_vs_design(ctx))
    log.info("noise / stability done (%.0fs)", time.time() - t0)
    rep["injection"] = injection(ctx)
    rep["sensitivity"] = sensitivity(cfg, ctx, coarse=coarse)
    rep["seconds"] = round(time.time() - t0)
    (out_dir / "accuracy.json").write_text(json.dumps(rep, indent=1, default=float, allow_nan=False))
    (out_dir / "accuracy.md").write_text(report_md(rep))
    return rep


def report_md(r: dict) -> str:
    L = ["# P1 accuracy checks", ""]
    L += ["## 1. Height noise between flights on stable hard ground (after bias removal)", "",
          "Std (robust) of the mean height difference over square blocks of side L – the error of a volume over such a block is ≈ L² × this.", "",
          "| Interval | bias | 200 m block spread / IQR | " + " | ".join(f"L={s['L_m']} m" for s in next(iter(r['noise'].values()))["by_scale"]) + " |",
          "|---|---|---|" + "---|" * len(next(iter(r['noise'].values()))["by_scale"])]
    for k, v in r["noise"].items():
        L.append(f"| {k} | {v['bias_cm']:+.1f} cm | {v['block_200m_spread_cm']} / {v['block_200m_iqr_cm']} cm | " +
                 " | ".join(f"{s['nmad_cm']} cm ({s['blocks']})" for s in v["by_scale"]) + " |")
    L += ["", "## 2. Inside the design area: road already finished in both flights (should not change)", "",
          "| Interval | area | median Δz | NMAD | " + " | ".join(f"L={s['L_m']} m" for s in next(iter(r['in_design'].values()))["by_scale"]) + " |",
          "|---|---|---|---|" + "---|" * len(next(iter(r['in_design'].values()))["by_scale"])]
    for k, v in r["in_design"].items():
        L.append(f"| {k} | {v['area_m2']:,} m² | {v['median_cm']} cm | {v['nmad_cm']} cm | " +
                 " | ".join(f"{s['nmad_cm']} cm ({s['blocks']})" for s in v["by_scale"]) + " |")
    f = r["finished_vs_design"]
    L += ["", f"## 3. As-built asphalt vs design OKD ({f['flight']}, cells within ±15 cm, {f['area_m2']:,} m²)", "",
          f"Median {f['median_cm']:+.1f} cm, NMAD {f['nmad_cm']} cm, percentiles (5/25/50/75/95): "
          + ", ".join(f"{v:+.1f}" for v in f["percentiles_cm"].values()) + " cm", ""]
    L += ["## 4. Synthetic objects injected into the latest survey surface", "",
          "| Object | Sites | true | recovered (median) | 5–95 % | ratio | masked share |", "|---|---|---|---|---|---|---|"]
    for k, v in r["injection"].items():
        L.append(f"| {k} | {v['sites']} | {v['true_m3']} m³ | {v['recovered_median_m3']} m³ | {v['recovered_p05_p95_m3'][0]} – {v['recovered_p05_p95_m3'][1]} | "
                 f"{v['ratio_median'] if v['ratio_median'] is not None else 'expect 0'} | {v['masked_cells_share']} |")
    S = r["sensitivity"]; base = S["baseline"]
    for iv in base:
        keys = list(base[iv].keys())
        L += ["", f"## 5. Method sensitivity – {iv} (change vs baseline)", "",
              "| Variant | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys),
              "| **baseline** | " + " | ".join(f"{base[iv][k]:,}" for k in keys) + " |"]
        for name, v in S.items():
            if name == "baseline":
                continue
            cells = []
            for k in keys:
                b, x = base[iv][k], v[iv][k]
                cells.append(f"{100 * (x - b) / b:+.1f} %" if b else f"{x:,}")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"
