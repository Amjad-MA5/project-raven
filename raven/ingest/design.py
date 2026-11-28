"""LandXML design surfaces -> rasters on the common grid + boundary polygons.

- Coordinates in these RIB Civil exports are Northing Easting Z (D5) -> swapped to E N Z.
- TINs are triangle soups; we rasterise face by face (barycentric), so breaklines are honoured exactly.
- Boundaries: outer polygons minus void polygons define where the surface exists.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lxml import etree
from rasterio.features import rasterize
from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union

from raven.grid import Grid

log = logging.getLogger(__name__)


@dataclass
class Surface:
    name: str
    vertices: np.ndarray        # (n, 3) E N Z
    faces: np.ndarray           # (m, 3) int indices
    outer: list                 # shapely polygons
    voids: list
    breaklines: list            # list of (k, 3) arrays

    @property
    def footprint(self):
        fp = unary_union([p for p in self.outer])
        if self.voids:
            fp = fp.difference(unary_union(self.voids))
        return fp


def _nez(text: str) -> np.ndarray:
    a = np.array(text.split(), dtype=float).reshape(-1, 3)
    return a[:, [1, 0, 2]]


def parse_landxml(path: Path) -> Surface:
    root = etree.parse(str(path)).getroot()
    for s in root.iter("{*}Surface"):
        ids, pts = [], []
        for p in s.iter("{*}P"):
            v = p.text.split()
            ids.append(int(p.get("id"))); pts.append((float(v[1]), float(v[0]), float(v[2])))
        if not pts:
            continue  # line-only "Linien" surfaces
        idmap = {i: k for k, i in enumerate(ids)}
        faces = [[idmap[int(x)] for x in f.text.split()] for f in s.iter("{*}F") if f.get("i") != "1"]
        outer, voids = [], []
        for b in s.iter("{*}Boundary"):
            poly = Polygon(_nez(b.find("{*}PntList3D").text)[:, :2]).buffer(0)
            (voids if b.get("bndType") == "void" else outer).append(poly)
        brk = [_nez(b.find("{*}PntList3D").text) for b in s.iter("{*}Breakline") if b.find("{*}PntList3D") is not None]
        return Surface(s.get("name"), np.array(pts), np.array(faces, dtype=np.int64), outer, voids, brk)
    raise ValueError(f"no TIN surface in {path}")


def rasterize_tin(surf: Surface, grid: Grid) -> np.ndarray:
    """Barycentric interpolation of every TIN face at the cell centres it covers."""
    z = np.full(grid.shape, np.nan, np.float32)
    V = surf.vertices
    res = grid.res
    for f in surf.faces:
        (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = V[f[0]], V[f[1]], V[f[2]]
        det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        if abs(det) < 1e-12:
            continue
        c0 = max(int(np.floor((min(x1, x2, x3) - grid.xmin) / res)), 0)
        c1 = min(int(np.floor((max(x1, x2, x3) - grid.xmin) / res)), grid.width - 1)
        r0 = max(int(np.floor((grid.ymax - max(y1, y2, y3)) / res)), 0)
        r1 = min(int(np.floor((grid.ymax - min(y1, y2, y3)) / res)), grid.height - 1)
        if c1 < c0 or r1 < r0:
            continue
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
        px = grid.xmin + (cc + 0.5) * res; py = grid.ymax - (rr + 0.5) * res
        l1 = ((y2 - y3) * (px - x3) + (x3 - x2) * (py - y3)) / det
        l2 = ((y3 - y1) * (px - x3) + (x1 - x3) * (py - y3)) / det
        l3 = 1 - l1 - l2
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        if inside.any():
            z[rr[inside], cc[inside]] = (l1 * z1 + l2 * z2 + l3 * z3)[inside]
    # clip to the official boundary (outer minus voids)
    m = rasterize([(surf.footprint, 1)], out_shape=grid.shape, transform=grid.transform).astype(bool)
    z[~m] = np.nan
    return z


def design_dir(cfg) -> Path:
    return cfg.derived_dir / "design"


def build_design(cfg, grid: Grid) -> dict:
    out = design_dir(cfg)
    meta = {}
    for key in ("subgrade", "finished"):
        src = cfg.raw_dir / cfg["design"][key]
        surf = parse_landxml(src)
        z = rasterize_tin(surf, grid)
        grid.write(out / f"{key}.tif", z, source=src.name, surface=surf.name)
        (out / f"{key}_footprint.geojson").write_text(json.dumps(
            {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"surface": surf.name},
                                                        "geometry": mapping(surf.footprint)}]}))
        meta[key] = dict(source=src.name, surface=surf.name, faces=int(len(surf.faces)),
                         area_m2=float(np.isfinite(z).sum() * grid.cell_area),
                         z_range=[float(np.nanmin(z)), float(np.nanmax(z))], breaklines=len(surf.breaklines))
        log.info("design %s: %s", key, meta[key])
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def is_cached(cfg) -> bool:
    d = design_dir(cfg)
    return (d / "subgrade.tif").exists() and (d / "finished.tif").exists()


def load_design(cfg, grid: Grid) -> dict:
    d = design_dir(cfg)
    return {"subgrade": grid.read(d / "subgrade.tif"), "finished": grid.read(d / "finished.tif")}
