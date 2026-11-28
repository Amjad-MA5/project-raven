"""Any road site: LandXML design surfaces + 2-3 drone flights (LAS/LAZ) -> a Raven site bundle with the bill.
Grid, design rasters, machine masks, centre line and bill as export_site_bundle.py does for K158, but every input comes
from the files. Usage: site_pipeline.py <out_dir> <design.xml>... -- <flight.laz>=<YYYY-MM-DD>...   site_pipeline.py --selftest"""
import base64, re, sys, time, warnings, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from export_site_bundle import MINPTS, SECTION_M, axis_from_okd, fmt_station, machine_mask, outlines, write_bundle

MARGIN_M, MAX_CELLS = 150.0, 25_000_000
TOP = {"okd", "oberkante", "top", "final", "fb", "finish", "deck", "asphalt", "fahrbahn"}
SUB = {"ep", "planum", "erdplanum", "subgrade", "formation", "earthworks"}


class SiteError(Exception):
    """Inputs Raven cannot build a site from; the message is shown to the user."""


def _tag(e):
    return e.tag.rsplit("}", 1)[-1]


def surfaces(path):
    """[(name, xyz (x=E, y=N), faces)] for every TIN Surface in a LandXML file (any LandXML version)."""
    out = []
    for s in ET.parse(path).getroot().iter():
        if _tag(s) != "Surface":
            continue
        ids, pts, faces = [], [], []
        for e in s.iter():
            t = _tag(e)
            if t == "P":
                ids.append(int(e.get("id"))); pts.append([float(v) for v in e.text.split()[:3]])
            elif t == "F" and e.get("i") != "1":
                faces.append([int(v) for v in e.text.split()[:3]])
        if not faces:
            continue
        ids = np.array(ids); ne = np.array(pts)
        lut = np.full(ids.max() + 1, -1); lut[ids] = np.arange(len(ids))
        F = lut[np.array(faces)]
        F = F[(F >= 0).all(1)]
        out.append((s.get("name") or Path(path).stem, np.c_[ne[:, 1], ne[:, 0], ne[:, 2]], F))  # LandXML: N E Z
    return out


def role(name):
    words = set(re.split(r"[^a-z0-9]+", name.lower()))
    return "okd" if words & TOP else "ep" if words & SUB else None


def raster(xyz, F, X0, Y0, NX, NY, cell, batch=4_000_000):
    """Barycentric rasterisation of the TIN's own faces at cell centres (compare.raster, vectorised); NaN outside.
    Real design TINs overlap where patches meet, so no triangulation library is used; a later face wins."""
    Z = np.full(NY * NX, np.nan, np.float32)
    p = (xyz - [X0, Y0, 0]) / [cell, cell, 1]  # local cell units; centres at i + 0.5
    a, b, c = p[F[:, 0]], p[F[:, 1]], p[F[:, 2]]
    lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    i0, i1 = np.clip(np.ceil(lo[:, 0] - 0.5), 0, NX).astype(np.int64), np.clip(np.floor(hi[:, 0] - 0.5) + 1, 0, NX).astype(np.int64)
    j0, j1 = np.clip(np.ceil(lo[:, 1] - 0.5), 0, NY).astype(np.int64), np.clip(np.floor(hi[:, 1] - 0.5) + 1, 0, NY).astype(np.int64)
    det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    w, h = np.maximum(i1 - i0, 0), np.maximum(j1 - j0, 0)
    keep = np.nonzero((w * h > 0) & (np.abs(det) > 1e-12))[0]
    n = (w * h)[keep]; ends = np.cumsum(n)
    start = 0
    while start < len(keep):  # faces in batches of ~batch candidate cells
        stop = max(int(np.searchsorted(ends, (ends[start - 1] if start else 0) + batch)), start + 1)
        k = keep[start:stop]; nk = n[start:stop]
        f = np.repeat(k, nk)
        r = np.arange(nk.sum()) - np.repeat(np.cumsum(nk) - nk, nk)  # index within each face's bbox
        gi = i0[f] + r % w[f]; gj = j0[f] + r // w[f]
        gx, gy = gi + 0.5, gj + 0.5
        A, B, C, D = a[f], b[f], c[f], det[f]
        l1 = ((B[:, 1] - C[:, 1]) * (gx - C[:, 0]) + (C[:, 0] - B[:, 0]) * (gy - C[:, 1])) / D
        l2 = ((C[:, 1] - A[:, 1]) * (gx - C[:, 0]) + (A[:, 0] - C[:, 0]) * (gy - C[:, 1])) / D
        l3 = 1 - l1 - l2
        m = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        Z[(gj * NX + gi)[m]] = (l1 * A[:, 2] + l2 * B[:, 2] + l3 * C[:, 2])[m]
        start = stop
    return Z.reshape(NY, NX)


def design_rasters(design_files, X0, Y0, NX, NY, cell, surfs=None):
    """(okd, ep): road top and subgrade. Roles by surface or file name, otherwise the higher surface is the road top;
    a single surface is the subgrade (earthworks level)."""
    surfs = surfs if surfs is not None else [(n if role(n) else f"{Path(f).stem} {n}", xyz, F)
                                             for f in design_files for n, xyz, F in surfaces(f)]
    if not surfs:
        raise SiteError("no TIN surface found in the design files")
    grids = [(role(n), raster(xyz, F, X0, Y0, NX, NY, cell)) for n, xyz, F in surfs]
    okd = np.full((NY, NX), np.nan, np.float32); ep = okd.copy()
    rest = []
    for r, z in grids:
        if r is None:
            rest.append(z); continue
        tgt = okd if r == "okd" else ep
        np.copyto(tgt, z, where=np.isnan(tgt))
    rest.sort(key=lambda z: np.nanmean(z) if np.isfinite(z).any() else -np.inf)
    for z in rest:  # unnamed surfaces: the lowest fills the subgrade, the others the road top
        tgt = ep if not np.isfinite(ep).any() else okd
        np.copyto(tgt, z, where=np.isnan(tgt))
    if not np.isfinite(ep).any():
        ep, okd = okd, ep
    return okd, ep


def site_grid(flight_files, design_bounds, cell=1.0):
    """1 m grid (x0, y0 = south-west corner) over the flights, clipped to the design area + MARGIN_M."""
    import laspy
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for f in flight_files:
        with laspy.open(f) as r:
            lo = np.minimum(lo, r.header.mins[:2]); hi = np.maximum(hi, r.header.maxs[:2])
    dlo, dhi = np.array(design_bounds[:2]) - MARGIN_M, np.array(design_bounds[2:]) + MARGIN_M
    lo, hi = np.maximum(lo, dlo), np.minimum(hi, dhi)
    if (hi <= lo).any():
        raise SiteError("the flights do not cover the design area (check that both use the same coordinate system)")
    X0, Y0 = np.floor(lo)
    while True:
        NX, NY = int(np.ceil((hi[0] - X0) / cell)), int(np.ceil((hi[1] - Y0) / cell))
        if NX * NY <= MAX_CELLS:
            return float(X0), float(Y0), NX, NY, cell
        cell *= 2


class Preview:
    """Live picture of the site for the processing screen: a coarse grid (<= PREVIEW_PX cells a side, row 0 = north)
    of what is known so far, plus design lines, machines, change and sections as they are found."""
    PREVIEW_PX, EVERY_S = 400, 1.0

    def __init__(self, X0, Y0, NX, NY, cell, publish):
        self.k = max(1, int(np.ceil(max(NX, NY) / self.PREVIEW_PX)))
        self.NX, self.NY = NX, NY
        self.w, self.h = -(-NX // self.k), -(-NY // self.k)
        self.state = {"grid": {"x0": X0, "y0": Y0 + NY * cell, "cell": cell * self.k, "w": self.w, "h": self.h},
                      "z": None, "zRange": None, "dz": None, "outline": None, "axis": None, "ticks": None,
                      "machines": None, "flight": None}
        self.publish, self.last = publish, 0.0

    def due(self):
        return time.monotonic() - self.last >= self.EVERY_S

    def coarse(self, a):
        """(NY, NX) south-first -> (h, w) north-first, mean of the finite cells."""
        k = self.k
        b = np.full((self.h * k, self.w * k), np.nan, np.float32); b[:self.NY, :self.NX] = a
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.ascontiguousarray(np.flipud(np.nanmean(b.reshape(self.h, k, self.w, k), axis=(1, 3)))).astype("<f4")

    def update(self, **kv):
        self.state.update(kv); self.last = time.monotonic()
        self.publish(dict(self.state))

    def heights(self, z, flight):
        c = self.coarse(z); f = c[np.isfinite(c)]
        self.update(z=base64.b64encode(c.tobytes()).decode(), flight=flight,
                    zRange=[float(v) for v in np.percentile(f, [2, 98])] if f.size else None)

    def change(self, dz):
        self.update(dz=base64.b64encode(self.coarse(dz).tobytes()).decode())


def grid_flight(path, X0, Y0, NX, NY, cell, progress=lambda f: None, snapshot=None, due=lambda: False):
    """Mean z per cell (NaN under MINPTS points), row 0 = south; every point is read. When due() says so, snapshot
    gets the mean heights so far (any number of points)."""
    import laspy
    cnt = np.zeros(NX * NY, np.int64); sumz = np.zeros(NX * NY)
    with laspy.open(path, laz_backend=laspy.LazBackend.LazrsParallel) as r:
        total, done = max(r.header.point_count, 1), 0
        for p in r.chunk_iterator(2_000_000):
            x, y, z = np.asarray(p.x), np.asarray(p.y), np.asarray(p.z)
            ix, iy = np.floor((x - X0) / cell).astype(np.int64), np.floor((y - Y0) / cell).astype(np.int64)
            ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
            i = iy[ok] * NX + ix[ok]
            cnt += np.bincount(i, minlength=NX * NY); sumz += np.bincount(i, z[ok], minlength=NX * NY)
            done += len(x); progress(min(done / total, 1.0))
            if snapshot is not None and due():
                snapshot(np.where(cnt > 0, sumz / np.maximum(cnt, 1), np.nan).reshape(NY, NX))
    return np.where(cnt >= MINPTS, sumz / np.maximum(cnt, 1), np.nan).astype(np.float32).reshape(NY, NX)


def build(dest, design_files, flights, project=None, progress=lambda stage, frac: None, preview=None):
    """flights = [(path, 'YYYY-MM-DD')], 2 or 3 of them. Writes the bundle to dest; returns the bill rows.
    `preview`, if given, receives the live site picture (Preview.state) as it builds up."""
    if not 2 <= len(flights) <= 3:
        raise SiteError("Raven needs 2 or 3 flights")
    if len({d for _, d in flights}) != len(flights):
        raise SiteError("every flight needs its own date")
    progress(0, 0.0)
    surfs = [(n if role(n) else f"{Path(f).stem} {n}", xyz, F) for f in design_files for n, xyz, F in surfaces(f)]
    if not surfs:
        raise SiteError("no TIN surface found in the design files")
    allp = np.concatenate([xyz for _, xyz, _ in surfs])
    X0, Y0, NX, NY, cell = site_grid([p for p, _ in flights], (*allp[:, :2].min(0), *allp[:, :2].max(0)))
    pv = Preview(X0, Y0, NX, NY, cell, preview or (lambda st: None))
    dems = {}
    for k, (path, date) in enumerate(sorted(flights, key=lambda f: f[1])):
        dems[date] = grid_flight(path, X0, Y0, NX, NY, cell, lambda f, k=k: progress(0, (k + f) / len(flights)),
                                 lambda z, date=date: pv.heights(z, date), pv.due)
        pv.heights(dems[date], date)
    progress(1, 0.0)
    progress(2, 0.0)
    okd, ep = design_rasters(None, X0, Y0, NX, NY, cell, surfs)
    foot = np.isfinite(okd) | np.isfinite(ep)
    for date, dem in dems.items():
        if not (foot & np.isfinite(dem)).any():
            raise SiteError(f"the flight of {date} does not cover the design area")
    axis = design_axis(surfs, allp)
    pv.update(outline=outlines(foot, X0, Y0, cell, every=6), axis=[[round(x, 1), round(y, 1)] for x, y, _ in axis[::10]])
    first, cur = min(dems), max(dems)

    def step(s):
        progress(s, 0.0)
        if s == 3:
            from scipy import ndimage
            lab, n = ndimage.label(machine_mask(dems[cur], okd, ep, dems[first]))
            big = [i + 1 for i, a in enumerate(ndimage.sum(lab > 0, lab, range(1, n + 1))) if a * cell * cell >= 10] if n else []
            cm = ndimage.center_of_mass(lab > 0, lab, big) if big else []  # specks under 10 m2 are noise, not machines
            pv.update(machines=[[round(X0 + (i + 0.5) * cell, 1), round(Y0 + (j + 0.5) * cell, 1)] for j, i in cm])
        elif s == 4:
            pv.change(np.where(foot, dems[cur] - dems[first], np.nan))
        elif s == 5:
            st = np.arange(0.0, axis[-1, 2] + 1e-9, SECTION_M)
            tx, ty = np.interp(st, axis[:, 2], axis[:, 0]), np.interp(st, axis[:, 2], axis[:, 1])
            i, j = ((tx - X0) // cell).astype(int), ((ty - Y0) // cell).astype(int)
            ok = (i >= 0) & (i < NX) & (j >= 0) & (j < NY)
            ok[ok] = np.isfinite(dems[cur][j[ok], i[ok]])  # only where the flights see the road
            pv.update(ticks=[[round(float(x), 1), round(float(y), 1), fmt_station(v)] for x, y, v, k in zip(tx, ty, st, ok) if k])

    rows = write_bundle(Path(dest), okd, ep, X0, Y0, cell, dems, project or {"name": "Road site", "number": "-"},
                        "", None, step, axis)
    progress(6, 0.0)
    progress(7, 0.0)
    return rows


def design_axis(surfs, allp, cell=1.0):
    """Centre line traced on the whole design, so stations are the road's own chainage even when the flights cover
    only part of it."""
    X0, Y0 = np.floor(allp[:, :2].min(0))
    while True:
        NX, NY = (int(np.ceil((m - o) / cell)) + 1 for m, o in zip(allp[:, :2].max(0), (X0, Y0)))
        if NX * NY <= MAX_CELLS:
            break
        cell *= 2
    okd, ep = design_rasters(None, float(X0), float(Y0), NX, NY, cell, surfs)
    return axis_from_okd(okd if np.isfinite(okd).any() else ep, float(X0), float(Y0), cell)


def selftest():
    import tempfile, laspy
    # A straight east-west road: subgrade 100 m, road top 100.5 m, 20 x 6 m, as two LandXML TINs.
    def landxml(name, z, y0, y1):
        P = [(1, 50.0, 0.0), (2, 50.0, 20.0), (3, 56.0, 20.0), (4, 56.0, 0.0)]
        P = [(i, y0 + (yy - 50.0) * (y1 - y0) / 6.0, xx) for i, yy, xx in P]
        pts = "".join(f'<P id="{i}">{n} {e} {z}</P>' for i, n, e in P)
        return (f'<LandXML xmlns="http://www.landxml.org/schema/LandXML-1.2"><Surfaces><Surface name="{name}">'
                f'<Definition surfType="TIN"><Pnts>{pts}</Pnts><Faces><F>1 2 3</F><F>1 3 4</F></Faces></Definition>'
                f'</Surface></Surfaces></LandXML>')

    def cloud(path, road_z, x_from=-40):
        xs, ys = np.meshgrid(np.arange(x_from, 60, 0.25) + 0.125, np.arange(10, 66, 0.25) + 0.125)
        zs = np.where((ys >= 50) & (ys < 56) & (xs >= 0) & (xs < 20), road_z, 99.0)
        h = laspy.LasHeader(point_format=6, version="1.4"); h.scales = [0.001] * 3; h.offsets = [0, 0, 0]
        las = laspy.LasData(h); las.x, las.y, las.z = xs.ravel(), ys.ravel(), zs.ravel(); las.write(path)

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "top.xml").write_text(landxml("Road OKD", 100.5, 50.0, 56.0)); (t / "sub.xml").write_text(landxml("EP", 100.0, 50.0, 56.0))
        cloud(t / "a.laz", 99.0); cloud(t / "b.laz", 100.0); cloud(t / "c.laz", 100.5)
        okd, ep = design_rasters([t / "top.xml", t / "sub.xml"], 0.0, 50.0, 20, 6, 1.0)
        assert np.isfinite(okd).all() and np.allclose(okd, 100.5) and np.allclose(ep, 100.0), (okd, ep)
        seen = []
        rows = build(t / "site", [t / "top.xml", t / "sub.xml"], [(t / "c.laz", "2026-03-01"), (t / "a.laz", "2025-01-01"),
                                                                    (t / "b.laz", "2025-06-01")], preview=seen.append)
        import base64 as b64
        last = seen[-1]; g = last["grid"]
        z = np.frombuffer(b64.b64decode(last["z"]), "<f4").reshape(g["h"], g["w"])
        dz = np.frombuffer(b64.b64decode(last["dz"]), "<f4").reshape(g["h"], g["w"])
        assert last["flight"] == "2026-03-01" and np.nanmax(z) == np.float32(100.5) and np.nanmin(z) == 99.0, last["flight"]
        assert np.nanmax(dz) == np.float32(1.5) and last["outline"] and last["axis"] and last["ticks"][0][2] == "0+000"
        assert [s["flight"] for s in seen if s["z"]][0] == "2025-01-01", "flights must be read oldest first"
        assert g["y0"] == 66.0 and g["x0"] == -40.0, g  # grid north-west corner (flights cover x -40..60, y 10..66)
        assert z[0, 0] == 99.0 and np.isnan(dz[0, 0]), (z[0, 0], dz[0, 0])  # row 0 = north: plain ground, outside design
        tot = lambda oz, k: sum(r[k] for r in rows if r["oz"] == oz)
        # 120 m2 of road: 1.5 m of fill when finished; built so far = all of it (the latest flight is at road top)
        assert abs(tot("01.0030", "qty_final") - 180) < 1 and abs(tot("01.0030", "qty_cumulative") - 180) < 1, rows
        assert abs(tot("01.0030", "qty_previous") - 120) < 1   # previous flight at subgrade: 1 m of fill
        assert tot("02.0040", "qty_final") == 120 and tot("02.0040", "qty_cumulative") == 120
        assert '"previous": "2025-06-01"' in (t / "site" / "measurements.json").read_text()
        # flights over the east half only: sections keep the road's own stations (the road starts at x = 0)
        cloud(t / "e1.laz", 99.0, x_from=10); cloud(t / "e2.laz", 100.5, x_from=10)
        rows = build(t / "east", [t / "top.xml", t / "sub.xml"], [(t / "e1.laz", "2025-01-01"), (t / "e2.laz", "2026-01-01")])
        import json
        axis = json.loads((t / "east" / "site.json").read_text())["design"]["axis"]
        assert axis[0][0] < 2 and axis[-1][2] > 15, (axis[0], axis[-1])
        assert abs(tot("01.0030", "qty_final") - 90) < 1, tot("01.0030", "qty_final")  # 60 m2 covered x 1.5 m
        try:
            build(t / "x", [t / "top.xml"], [(t / "a.laz", "2025-01-01")]); raise AssertionError("one flight accepted")
        except SiteError:
            pass
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        k = sys.argv.index("--")
        fl = [(Path(a.split("=")[0]), a.split("=")[1]) for a in sys.argv[k + 1:]]
        build(Path(sys.argv[1]), [Path(a) for a in sys.argv[2:k]], fl,
              progress=lambda s, f: print(f"\rstage {s} {f:4.0%}", end="", flush=True))
