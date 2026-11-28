"""Local labelling tool for the experiment pack (points + reference patches).

    pixi run python -m raven.experiment.labeler [--dir outputs/experiment] [--port 8010] [--labeller NAME]

Serves only on 127.0.0.1. Reads the dated tile RGB GeoTIFFs (T1..T3) and, for zoom, the original orthophotos.
Never loads model predictions or 3D change layers. Writes only label_points.gpkg (layer label_points) and
gt_patches.gpkg (layers jan, nov); the boundaries layer is copied through unchanged. Every write goes to a temp
copy that atomically replaces the file, so close the layers in QGIS while labelling here.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from affine import Affine
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import rasterize, shapes
from rasterio.windows import from_bounds
from shapely.geometry import box, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["asphalt", "gravel", "bare_soil", "vegetation", "other"]
CID = {c: i + 1 for i, c in enumerate(CLASSES)}
LAYER = {"2026-01-15": "jan", "2026-11-05": "nov"}
ORTHO = {"2026-01-15": ROOT / "data/incoming/bunte-sciebo/Orthofotos/24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff",
         "2026-11-05": ROOT / "data/raw/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif"}
FLAG = 10          # label raster value = class id (+10 when flagged for review); 0 = unlabelled
RES = 0.05


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class Store:
    def __init__(self, d: Path, labeller: str):
        self.d, self.labeller, self.lock = d, labeller, threading.Lock()
        self.pts_path, self.gt_path = d / "label_points.gpkg", d / "gt_patches.gpkg"
        self.tiles = {}
        bounds = gpd.read_file(self.gt_path, layer="boundaries").set_index("tile")
        for t in sorted(bounds.index):
            with rasterio.open(d / t / "2026-01-15_rgb.tif") as s:
                tr, shp = s.transform, s.shape
            pb = bounds.loc[t].geometry.bounds
            c0, r0 = ~tr * (pb[0], pb[3])
            self.tiles[t] = dict(transform=tr, bounds=list(rasterio.transform.array_bounds(*shp, tr))[::1], shape=shp,
                                 patch=list(pb), patch_rc=[int(round(r0)), int(round(c0))],
                                 patch_px=[int(round((pb[3] - pb[1]) / RES)), int(round((pb[2] - pb[0]) / RES))])

    # ------------------------------------------------------------------ files
    def _write(self, path: Path, layers: dict):
        """Copy the GeoPackage, overwrite the given layers in the copy, then atomically replace the original."""
        fd, tmp = tempfile.mkstemp(suffix=".gpkg", dir=path.parent, prefix=".label-")
        os.close(fd)
        try:
            shutil.copyfile(path, tmp)
            for name, (df, gtype) in layers.items():
                pyogrio.write_dataframe(df, tmp, layer=name, geometry_type=gtype, layer_options={"OVERWRITE": "YES"})
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def points(self):
        p = gpd.read_file(self.pts_path, layer="label_points")
        for c in ("note", "label_source", "labelled_at"):
            if c not in p:
                p[c] = pd.Series([None] * len(p), dtype=object)
        return p

    def points_json(self):
        p = self.points()
        out = []
        for _, r in p.iterrows():
            t = self.tiles[r.tile]
            col, row = ~t["transform"] * (r.geometry.x, r.geometry.y)
            cls = r["class"] if isinstance(r["class"], str) and r["class"] else None
            note = r["note"] if isinstance(r["note"], str) and r["note"] else ""
            out.append(dict(id=r["id"], tile=r.tile, date=r.date, x=r.geometry.x, y=r.geometry.y, row=row, col=col,
                            cls=cls, note=note, source=r["label_source"] if isinstance(r["label_source"], str) else ""))
        return out

    def set_point(self, pid, cls, note):
        if cls is not None and cls not in CLASSES:
            raise ValueError(f"unknown class {cls}")
        with self.lock:
            p = self.points()
            i = p.index[p["id"] == pid]
            if len(i) != 1:
                raise KeyError(pid)
            for c in ("class", "note", "label_source", "labelled_at"):
                p[c] = p[c].astype(object)
            p.loc[i, "class"] = cls
            p.loc[i, "note"] = note or None
            p.loc[i, "label_source"] = f"human:{self.labeller}" if self.labeller else "human"
            p.loc[i, "labelled_at"] = now()
            self._write(self.pts_path, {"label_points": (p, "Point")})

    def patch_transform(self, tile):
        pb = self.tiles[tile]["patch"]
        return Affine(RES, 0, pb[0], 0, -RES, pb[3])

    def gt(self, date):
        g = gpd.read_file(self.gt_path, layer=LAYER[date])
        for c in ("needs_review", "note", "label_source", "labeller", "updated_at"):
            if c not in g:
                g[c] = pd.Series([None] * len(g), dtype=object)
        return g

    def get_patch(self, tile, date):
        g = self.gt(date)
        g = g[g.tile == tile]
        h, w = self.tiles[tile]["patch_px"]
        items = []
        for _, r in g.iterrows():
            v = CID.get(r["class"], 0)
            if v and str(r["needs_review"]) in ("1", "1.0", "True"):
                v += FLAG
            items.append((r.geometry, v))
        arr = rasterize(items, out_shape=(h, w), transform=self.patch_transform(tile), dtype="uint8", fill=0) if items else np.zeros((h, w), np.uint8)
        notes = {}
        for _, r in g.iterrows():
            if isinstance(r["note"], str) and r["note"]:
                c = r.geometry.representative_point()
                notes[f"{c.x:.1f},{c.y:.1f}"] = r["note"]
        return arr, notes

    def set_patch(self, tile, date, arr):
        h, w = self.tiles[tile]["patch_px"]
        arr = arr.reshape(h, w)
        tr = self.patch_transform(tile)
        rows = []
        stamp = now()
        for geom, v in shapes(arr, connectivity=4, transform=tr):
            v = int(v)
            cls = CLASSES[v % FLAG - 1] if v % FLAG else None
            rows.append(dict(tile=tile, date=date, **{"class": cls}, needs_review=int(v > FLAG), note=None,
                             label_source=f"human:{self.labeller}" if self.labeller else "human", labeller=self.labeller or None,
                             updated_at=stamp, geometry=shape(geom)))
        with self.lock:
            g = self.gt(date)
            keep = g[g.tile != tile]
            new = gpd.GeoDataFrame(rows, geometry="geometry", crs=g.crs)
            out = pd.concat([keep, new], ignore_index=True)
            out = gpd.GeoDataFrame(out, geometry="geometry", crs=g.crs)
            for c in ("tile", "date", "class", "note", "label_source", "labeller", "updated_at"):
                out[c] = out[c].astype(object).where(out[c].notna(), None)
            out["needs_review"] = pd.to_numeric(out["needs_review"], errors="coerce").fillna(0).astype("int32")
            self._write(self.gt_path, {LAYER[date]: (out, "Polygon")})
        return self.patch_stats(tile, date)

    def patch_stats(self, tile, date):
        g = self.gt(date)
        g = g[g.tile == tile]
        patch = box(*self.tiles[tile]["patch"])
        classed = g[g["class"].isin(CLASSES)]
        cu = unary_union(list(classed.geometry)) if len(classed) else None
        au = unary_union(list(g.geometry)) if len(g) else None
        area = {c: round(float(classed[classed["class"] == c].area.sum()), 2) for c in CLASSES}
        flagged = g[pd.to_numeric(g["needs_review"], errors="coerce").fillna(0) > 0]
        return dict(tile=tile, date=date, patch_m2=round(patch.area, 2),
                    labelled_m2=round(cu.intersection(patch).area, 2) if cu is not None else 0.0,
                    gap_m2=round(patch.difference(cu).area, 2) if cu is not None else round(patch.area, 2),
                    overlap_m2=round(float(g.area.sum() - au.area), 4) if au is not None else 0.0,
                    outside_m2=round(au.difference(patch).area, 4) if au is not None else 0.0,
                    n_polygons=len(g), class_m2=area,
                    flagged=[dict(cls=r["class"], m2=round(r.geometry.area, 2),
                                  x=round(r.geometry.representative_point().x, 1), y=round(r.geometry.representative_point().y, 1))
                             for _, r in flagged.iterrows()])

    def status(self):
        pts = self.points_json()
        by = {}
        for p in pts:
            k = f"{p['tile']} {p['date']}"
            b = by.setdefault(k, dict(total=0, labelled=0, blank_ids=[], noted_ids=[], classes={c: 0 for c in CLASSES}))
            b["total"] += 1
            if p["cls"]:
                b["labelled"] += 1; b["classes"][p["cls"]] += 1
            else:
                b["blank_ids"].append(p["id"])
            if p["note"]:
                b["noted_ids"].append(p["id"])
        patches = [self.patch_stats(t, d) for t in self.tiles for d in LAYER]
        ok = all(p["gap_m2"] <= 0.0025 and p["overlap_m2"] <= 0.0025 and p["outside_m2"] <= 0.0025 for p in patches)
        return dict(points=by, n_points=len(pts), n_labelled=sum(1 for p in pts if p["cls"]),
                    ambiguous=[dict(id=p["id"], note=p["note"]) for p in pts if not p["cls"] and p["note"]],
                    patches=patches, gt_scoreable=ok, labeller=self.labeller)


def native_png(date, x, y, size, px, enhance=False):
    """Crop of the original orthophoto. Small crops are read at full native resolution (no overview, no
    resampling) and upscaled once with Lanczos; enhance = per-channel 1-99 % stretch + unsharp mask for texture."""
    from PIL import ImageFilter
    with rasterio.open(ORTHO[date]) as s:
        b = (x - size / 2, y - size / 2, x + size / 2, y + size / 2)
        w = from_bounds(*b, transform=s.transform)
        native = max(1, int(round(w.width)))
        if native <= 3 * px:     # read every native pixel, resample once on output
            a = s.read([1, 2, 3], window=w, out_shape=(3, native, native), resampling=Resampling.nearest, boundless=True, fill_value=0)
        else:                    # large context views: let GDAL average down
            a = s.read([1, 2, 3], window=w, out_shape=(3, px, px), resampling=Resampling.average, boundless=True, fill_value=0)
    a = np.moveaxis(a, 0, -1)
    if enhance:
        f = a.astype(np.float32)
        valid = f.sum(-1) > 0
        for c in range(3):
            if valid.any():
                lo, hi = np.percentile(f[..., c][valid], (1, 99))
                f[..., c] = (f[..., c] - lo) / max(hi - lo, 1) * 255
        a = np.clip(f, 0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    if im.width != px:
        im = im.resize((px, px), Image.LANCZOS)
    if enhance:
        im = im.filter(ImageFilter.UnsharpMask(radius=2, percent=90, threshold=2))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def tile_png(d: Path, tile, date):
    with rasterio.open(d / tile / f"{date}_rgb.tif") as s:
        a = s.read([1, 2, 3])
    buf = io.BytesIO()
    Image.fromarray(np.moveaxis(a, 0, -1)).save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def make_handler(store: Store):
    html = (Path(__file__).parent / "labeler.html").read_bytes()
    cache = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype="application/json", code=200):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    return self.send(html, "text/html; charset=utf-8")
                if u.path == "/api/meta":
                    return self.send(dict(classes=CLASSES, dates=list(LAYER), labeller=store.labeller,
                                          tiles={t: dict(bounds=v["bounds"], patch=v["patch"], patch_rc=v["patch_rc"], patch_px=v["patch_px"],
                                                         shape=v["shape"]) for t, v in store.tiles.items()}))
                if u.path == "/api/points":
                    return self.send(store.points_json())
                if u.path == "/api/status":
                    return self.send(store.status())
                if u.path == "/api/patch":
                    arr, notes = store.get_patch(q["tile"], q["date"])
                    return self.send(dict(data=base64.b64encode(arr.tobytes()).decode(), shape=arr.shape, notes=notes,
                                          stats=store.patch_stats(q["tile"], q["date"])))
                if u.path == "/img/tile":
                    k = (q["tile"], q["date"])
                    if k not in cache:
                        cache[k] = tile_png(store.d, *k)
                    return self.send(cache[k], "image/png")
                if u.path == "/img/native":
                    return self.send(native_png(q["date"], float(q["x"]), float(q["y"]), float(q["size"]), min(int(q["px"]), 2400),
                                                q.get("enh") == "1"), "image/png")
                if u.path == "/img/contact":
                    return self.send((store.d / q["tile"] / f"{q['date']}_contact.jpg").read_bytes(), "image/jpeg")
                self.send({"error": "not found"}, code=404)
            except Exception as e:  # report to the page
                self.send({"error": f"{type(e).__name__}: {e}"}, code=500)

        def do_POST(self):
            u = urlparse(self.path)
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            try:
                if u.path == "/api/point":
                    store.set_point(body["id"], body.get("cls"), body.get("note", ""))
                    return self.send({"ok": True})
                if u.path == "/api/patch":
                    arr = np.frombuffer(base64.b64decode(body["data"]), np.uint8)
                    return self.send(store.set_patch(body["tile"], body["date"], arr))
                if u.path == "/api/done":
                    st = store.status()
                    st["confirmed_at"] = now()
                    (store.d / "labels_status.json").write_text(json.dumps(st, indent=1))
                    return self.send(st)
                self.send({"error": "not found"}, code=404)
            except Exception as e:
                self.send({"error": f"{type(e).__name__}: {e}"}, code=500)

    return H


def main():
    ap = argparse.ArgumentParser(prog="raven.experiment.labeler")
    ap.add_argument("--dir", default=str(ROOT / "outputs/experiment"))
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--labeller", default="", help="name or initials stored with each label")
    a = ap.parse_args()
    store = Store(Path(a.dir).resolve(), a.labeller)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(store))
    print(f"Labeller on http://127.0.0.1:{a.port}/  (pack {store.d})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
