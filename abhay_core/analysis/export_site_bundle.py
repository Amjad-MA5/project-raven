"""Export a Raven site bundle (docs/superpowers/specs/2026-11-28-raven-site-view-design.md) from our analysis outputs.
Reads analysis/out/{design_rasters,K158_<date>}.npz (one shared 1 m grid, row 0 = south edge) and the orthophoto;
writes site.json, float32 rasters (row 0 = north, NaN = no data), machine masks, orthophoto JPEG overview + tiles, and Raven's
measurements.json for the contract items we can measure.
Usage: export_site_bundle.py <analysis_out_dir> <ortho.tif> <out_dir>      export_site_bundle.py --selftest"""
import json, sys
from pathlib import Path
import numpy as np

TOL, LOD, MINPTS = 0.05, 0.10, 4          # as compare.py
SECTION_M, MAX_OFFSET_M = 200.0, 40.0     # bill sections; cells farther from the axis count as "off main axis"
FIRST, PREVIOUS, CURRENT = "2025-01-22", "2026-01-15", "2026-11-05"
VOL = "DGM-Differenz 1 m, getrennt an EP/OKD"
AREA = "Fläche nach Schichtstatus (±5 cm)"
ITEMS = [  # oz, unit, method, status, note
    ("01.0020", "m3", VOL, "ok", ""),
    ("01.0030", "m3", VOL, "ok", ""),
    ("01.0040", "m2", AREA, "ok", ""),
    ("02.0020", "m2", AREA, "ok", ""),                 # asphalt base course (top = OKD - 10 cm)
    ("02.0030", "m2", AREA, "check", "Schichten von 4–6 cm liegen unter der Höhenauflösung von ±5 cm"),  # binder
    ("02.0040", "m2", AREA, "check", "Schichten von 4–6 cm liegen unter der Höhenauflösung von ±5 cm"),  # surface
]
OFF_AXIS = "außerhalb der Hauptachse (Einmündungen)"


def load_dem(npz_path):
    g = np.load(npz_path)
    return np.where(g["cnt"] >= MINPTS, g["sumz"] / np.maximum(g["cnt"], 1), np.nan).astype(np.float32)


def to_f32(z):
    """Float32, rows flipped to north-first. Not quantized: the +-5 cm layer states flip at cm steps."""
    return np.flipud(z).astype("<f4")


def cell_xy(js, is_, x0, y0, cell):
    return x0 + (is_ + 0.5) * cell, y0 + (js + 0.5) * cell


def axis_from_okd(okd, x0, y0, cell, step=5.0, half_width=12.0):
    """Track the main road from its north end (west end for a road running east-west): per step, the median
    cross-offset of OKD cells in a slice ahead."""
    js, is_ = np.nonzero(np.isfinite(okd))
    px, py = cell_xy(js, is_, x0, y0, cell)
    if np.ptp(py) >= np.ptp(px):
        top = py >= py.max() - cell / 2
        c = np.array([np.median(px[top]), py.max()]); d = np.array([0.0, -1.0])
    else:
        west = px <= px.min() + cell / 2
        c = np.array([px.min(), np.median(py[west])]); d = np.array([1.0, 0.0])
    pts = [c.copy()]
    for _ in range(100000):
        rel = np.stack([px - c[0], py - c[1]], 1)
        n = np.array([-d[1], d[0]])
        along, across = rel @ d, rel @ n
        near = np.abs(across) <= half_width
        sl = near & (np.abs(along - step) <= step / 2)
        if sl.sum() < 3:
            ahead = near & (along > 0) & (along <= step * 1.5)
            if ahead.any():
                pts.append(c + along[ahead].max() * d + np.median(across[ahead]) * n)
            break
        nc = c + step * d + np.median(across[sl]) * n
        nd = (nc - c) / np.linalg.norm(nc - c)
        d = (d + nd) / np.linalg.norm(d + nd); c = nc
        pts.append(c.copy())
    p = np.array(pts)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.arange(0, seg[-1] + 1e-9, 1.0)
    p = np.stack([np.interp(s, seg, p[:, 0]), np.interp(s, seg, p[:, 1])], 1)
    if len(p) > 11:  # 11 m moving average, ends held
        k = np.ones(11) / 11
        p = np.stack([np.convolve(np.pad(p[:, i], 5, mode="edge"), k, "valid") for i in (0, 1)], 1)
    st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.column_stack([p, st])


def station_of(axis, xs, ys):
    """Projection onto the axis polyline: (station, signed offset, on_axis). Offset > 0 = left of travel."""
    from scipy.spatial import cKDTree
    a = axis[:, :2]; k = cKDTree(a).query(np.column_stack([xs, ys]))[1]
    best = np.full(len(xs), np.inf); sta = np.zeros(len(xs)); off = np.zeros(len(xs)); on = np.zeros(len(xs), bool)
    for kk in (k - 1, k):  # the segments either side of the nearest vertex
        ok = (kk >= 0) & (kk < len(a) - 1); kk = np.clip(kk, 0, len(a) - 2)
        p0, p1 = a[kk], a[kk + 1]; v = p1 - p0; L = np.linalg.norm(v, axis=1)
        u = v / L[:, None]; r = np.column_stack([xs, ys]) - p0
        t = np.einsum("ij,ij->i", r, u); tc = np.clip(t, 0, L)
        o = u[:, 0] * r[:, 1] - u[:, 1] * r[:, 0]
        dist = np.hypot(t - tc, o)
        inside = ~(((kk == 0) & (t < 0)) | ((kk == len(a) - 2) & (t > L)))
        better = ok & (dist < best)
        best[better] = dist[better]; sta[better] = axis[kk, 2][better] + tc[better]
        off[better] = o[better]; on[better] = inside[better]
    return sta, off, on


def target_of(okd, ep):
    return np.where(np.isfinite(okd), okd, ep)


def machine_mask(dem, okd, ep, dem_first):
    from scipy import ndimage
    foot = np.isfinite(okd) | np.isfinite(ep)
    ref = np.fmax(target_of(okd, ep), dem_first)
    hi = foot & np.isfinite(dem) & (dem - ref > 1.0)
    lab, n = ndimage.label(hi, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros(dem.shape, np.uint8)
    size = np.bincount(lab.ravel())
    keep = size < 2000; keep[0] = False
    return keep[lab].astype(np.uint8)


def quality(dem_a, dem_b, foot):
    dz = dem_b - dem_a; v = np.isfinite(dz)
    stable = v & ~foot & (np.abs(dz) < 0.5)
    if not stable.any():  # clouds cropped to the design area: no unchanged ground to align on
        return {"bias_m": 0.0, "nmad_m": 0.0, "coverage_pct": float(100 * (foot & v).sum() / max(foot.sum(), 1))}
    bias = float(np.median(dz[stable]))
    return {"bias_m": bias, "nmad_m": float(1.4826 * np.median(np.abs(dz[stable] - bias))),
            "coverage_pct": float(100 * (foot & v).sum() / max(foot.sum(), 1))}


def states(dem, okd, ep):
    """compare.py's five states; 5 = no data / outside footprint."""
    foot = np.isfinite(ep) | np.isfinite(okd); v = foot & np.isfinite(dem); has_okd = np.isfinite(okd)
    st = np.full(dem.shape, 5, np.uint8)
    with np.errstate(invalid="ignore"):
        st[v & (dem < ep - TOL)] = 4
        st[v & (dem > target_of(okd, ep) + TOL)] = 3
        st[v & (np.abs(dem - ep) <= TOL)] = 2
        st[v & has_okd & (dem > ep + TOL) & (dem < okd - TOL)] = 1
        st[v & has_okd & (np.abs(dem - okd) <= TOL)] = 0
    return st


def _mask(masks, *dates):
    m = None
    for d in dates:
        if d in masks:
            m = masks[d].astype(bool) if m is None else (m | masks[d].astype(bool))
    return m


def volume(dz, cells, mask):
    """Cut and fill (positive numbers) of bias-corrected change dz in cells, outside the mask, deadband LOD."""
    v = cells & np.isfinite(dz)
    if mask is not None:
        v &= ~mask
    d = dz[v]
    return float(-d[d < -LOD].sum()), float(d[d > LOD].sum()), int(v.sum())


def layer_areas(dem, okd, ep, cells):
    st = states(dem, okd, ep); has = np.isfinite(okd) & np.isfinite(dem) & cells
    with np.errstate(invalid="ignore"):
        top = dem <= okd + TOL
        return {"01.0040": cells & np.isin(st, (0, 1, 2)),
                "02.0020": has & top & (dem >= okd - 0.10 - TOL),   # base course laid (binder + surface missing)
                "02.0030": has & top & (dem >= okd - 0.04 - TOL),   # binder laid (surface missing)
                "02.0040": cells & (st == 0)}                       # surface course laid


def final_quantities(cells, dem_first, okd, ep):
    """{oz: quantity when the design is fully built}, by the same rules as item_quantities applied to the design
    surface, from the first flight; cells (m3 or cell counts)."""
    target = target_of(okd, ep)
    cut, fill, _ = volume(target - dem_first, cells, None)
    out = {"01.0020": cut, "01.0030": fill}
    out.update({oz: float(r.sum()) for oz, r in layer_areas(target, okd, ep, cells).items()})
    return out


def item_quantities(cells, dems, okd, ep, masks, biases=None, details=None, dates=None):
    """{oz: (previous, cumulative)} in cells (m3 or cell counts); previous at PREVIOUS, cumulative at CURRENT, from
    FIRST. `details`, if given, receives the counted volume cells and the current area regions (for uncertainty)."""
    first, prev, cur = dates or (FIRST, PREVIOUS, CURRENT)
    foot = np.isfinite(okd) | np.isfinite(ep)
    if biases is None:
        biases = {d: quality(dems[first], dems[d], foot)["bias_m"] for d in (prev, cur)}
    out = {}
    vols = {d: volume(dems[d] - dems[first] - biases[d], cells, _mask(masks, first, d)) for d in (prev, cur)}
    out["01.0020"] = (vols[prev][0], vols[cur][0])
    out["01.0030"] = (vols[prev][1], vols[cur][1])
    areas = {d: layer_areas(dems[d], okd, ep, cells) for d in (prev, cur)}
    for oz in areas[cur]:
        out[oz] = (float(areas[prev][oz].sum()), float(areas[cur][oz].sum()))
    if details is not None:
        details.update(counted=vols[cur][2], areas=areas[cur])
    return out


def fmt_station(s):
    return f"{int(s // 1000)}+{int(round(s % 1000)):03d}"


def measurements(dems, okd, ep, axis, masks, x0, y0, cell, section_m=SECTION_M, max_offset=MAX_OFFSET_M, dates=None):
    from scipy import ndimage
    dates = dates or (FIRST, PREVIOUS, CURRENT)
    first, prev, cur = dates
    foot = np.isfinite(okd) | np.isfinite(ep)
    biases = {d: quality(dems[first], dems[d], foot)["bias_m"] for d in (prev, cur)}
    js, is_ = np.nonzero(foot)
    sta, off, on = station_of(axis, *cell_xy(js, is_, x0, y0, cell))
    main = on & (np.abs(off) <= max_offset)
    length = float(axis[-1, 2])
    groups = []
    for k in range(int(length // section_m) + 1):
        a, b = k * section_m, min((k + 1) * section_m, length)
        sel = main & (sta >= a) & ((sta < b) | ((k + 1) * section_m >= length))
        groups.append((a, b, sel, ""))
    # Raven needs station_to > station_from and flags overlapping rows: a nominal 1 m just past the axis end
    groups.append((length, length + 1.0, ~main, OFF_AXIS))
    rows = []
    for k, (a, b, sel, note) in enumerate(groups):
        cells = np.zeros(foot.shape, bool); cells[js[sel], is_[sel]] = True
        if not cells.any():
            continue
        det = {}
        q = item_quantities(cells, dems, okd, ep, masks, biases, det, dates)
        fin = final_quantities(cells, dems[first], okd, ep)
        for oz, unit, method, status, inote in ITEMS:
            prv, cum = q[oz]
            if unit == "m3":
                unc = abs(biases[cur]) * det["counted"] * cell * cell
            else:
                reg = det["areas"][oz]
                unc = float((reg & ~ndimage.binary_erosion(reg)).sum()) * cell * cell
            rows.append({
                "id": f"{oz}-{k:03d}", "oz": oz, "unit": unit,
                "station_from": round(a, 1), "station_to": round(b, 1), "side": "B",
                "qty_previous": round(prv * cell * cell, 3),
                "qty_cumulative": round(cum * cell * cell, 3),
                "qty_period": round((cum - prv) * cell * cell, 3),
                "qty_final": round(fin[oz] * cell * cell, 3),
                "uncertainty": round(unc, 3), "method": method,
                "evidence_ref": f"Site {fmt_station(a)}–{fmt_station(b)}",
                "status": "check" if note else status, "note": note or inote,
            })
    return rows


def outlines(foot, x0, y0, cell, every=3):
    """Footprint outline rings in metres (contourpy ships with matplotlib)."""
    import contourpy
    lines = contourpy.contour_generator(z=np.pad(foot, 1).astype(float)).lines(0.5)
    return [[[round(x0 + (i - 0.5) * cell, 2), round(y0 + (j - 0.5) * cell, 2)] for i, j in ln[::every]]
            for ln in lines if len(ln) >= 3 * every]


def ortho_jpeg(src, bounds, px, path):
    """Read the orthophoto over bounds (xmin, ymin, xmax, ymax) at px x px-ish, alpha 0 -> dark, write JPEG."""
    from PIL import Image
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    h = max(1, round(px[1])); wd = max(1, round(px[0]))
    img = np.full((h, wd, 3), 17, np.uint8)
    xmin, ymin, xmax, ymax = bounds; sb = src.bounds
    ix0, iy0, ix1, iy1 = max(xmin, sb.left), max(ymin, sb.bottom), min(xmax, sb.right), min(ymax, sb.top)
    if ix1 > ix0 and iy1 > iy0:  # read only inside the image: boundless reads skip the overviews (full 2.5 cm decode)
        sx, sy = wd / (xmax - xmin), h / (ymax - ymin)
        c0, c1 = round((ix0 - xmin) * sx), round((ix1 - xmin) * sx)
        r0, r1 = round((ymax - iy1) * sy), round((ymax - iy0) * sy)
        if c1 > c0 and r1 > r0:
            a = src.read(window=from_bounds(ix0, iy0, ix1, iy1, transform=src.transform),
                         out_shape=(src.count, r1 - r0, c1 - c0), resampling=Resampling.bilinear)
            rgb = a[:3].transpose(1, 2, 0).astype(np.float32)
            alpha = (a[3] / 255.0)[..., None] if src.count >= 4 else 1.0
            img[r0:r1, c0:c1] = (rgb * alpha + 17 * (1 - alpha)).clip(0, 255).astype(np.uint8)
    Image.fromarray(img).save(path, quality=82)


def export(out_dir, ortho_path, dest):
    d = np.load(out_dir / "design_rasters.npz")
    X0, Y0, _, _ = d["grid"]
    dems = {t: load_dem(out_dir / f"K158_{t}.npz") for t in (FIRST, PREVIOUS, CURRENT)}
    write_bundle(dest, d["okd"], d["ep"], float(X0), float(Y0), 1.0, dems,
                 {"name": "K158 Verlegung", "number": "24-0698"}, "EPSG:25832", ortho_path)


def write_bundle(dest, okd, ep, X0, Y0, cell, dems, project, crs="", ortho_path=None, step=lambda stage: None, axis=None):
    """Write a site bundle. Rasters have row 0 = south edge; dems = {ISO date: dem}, at least two flights. The earliest
    flight is the starting ground, the latest the current one, the one before it the previous (= first with two)."""
    from scipy import ndimage
    dest.mkdir(parents=True, exist_ok=True)
    okd, ep = okd.astype(np.float32), ep.astype(np.float32)
    NY, NX = okd.shape
    foot = np.isfinite(okd) | np.isfinite(ep)
    dates = sorted(dems)
    first, prev, cur = dates[0], dates[-2], dates[-1]
    step(3)
    masks = {t: machine_mask(dems[t], okd, ep, dems[first]) for t in dates[1:]}
    if axis is None:
        axis = axis_from_okd(okd if np.isfinite(okd).any() else ep, X0, Y0, cell)
    print(f"axis {axis[-1, 2]:,.0f} m, {len(axis)} points; masks " +
          ", ".join(f"{t}: {m.sum():,} m2" for t, m in masks.items()))

    for name, z in [("okd", okd), ("ep", ep)] + [(f"dem_{t}", dems[t]) for t in dates]:
        to_f32(z).tofile(dest / f"{name}.f32")
    for t, m in masks.items():
        np.flipud(m).astype(np.uint8).tofile(dest / f"mask_{t}.u8")

    image = {}
    if ortho_path:  # overview at 1 m over the footprint bbox + 50 m, 256 m tiles at 0.125 m where the corridor is
        import rasterio
        js, is_ = np.nonzero(foot)
        ov = [round(v) for v in (X0 + is_.min() - 50, Y0 + js.min() - 50, X0 + is_.max() + 51, Y0 + js.max() + 51)]
        tiles = []
        with rasterio.open(ortho_path) as src:
            ortho_jpeg(src, ov, ((ov[2] - ov[0]), (ov[3] - ov[1])), dest / "ortho_ov.jpg")
            near = ndimage.binary_dilation(foot, iterations=30)
            T = 256
            for r in range(int(np.ceil(NY / T))):          # r = 0 is the north row of tiles
                for c in range(int(np.ceil(NX / T))):
                    j1 = NY - r * T; j0 = max(0, j1 - T); i0 = c * T; i1 = min(NX, i0 + T)
                    if not near[j0:j1, i0:i1].any():
                        continue
                    b = (X0 + i0, Y0 + j0, X0 + i1, Y0 + j1)
                    f = f"ortho_t_{r:02d}_{c:02d}.jpg"
                    ortho_jpeg(src, b, ((i1 - i0) * 8, (j1 - j0) * 8), dest / f)
                    tiles.append({"href": f, "bounds": list(map(float, b))})
        image = {"image": {"overview": {"href": "ortho_ov.jpg", "bounds": list(map(float, ov))}, "tiles": tiles}}
        print(f"ortho: overview + {len(tiles)} tiles")

    step(4)
    pairs = list(zip(dates, dates[1:])) + ([(first, cur)] if len(dates) > 2 else [])
    qual = [{"from": a, "to": b, **quality(dems[a], dems[b], foot)} for a, b in pairs]
    step(5)
    rows = measurements(dems, okd, ep, axis, masks, X0, Y0, cell, dates=(first, prev, cur))
    q = next(e for e in qual if e["to"] == cur and e["from"] == (prev if prev != cur else first))
    (dest / "measurements.json").write_text(json.dumps({
        "project": project,
        "flights": {"previous": prev, "current": cur},
        "quality": {"alignment_offset_m": round(q["bias_m"], 4), "alignment_noise_m": round(q["nmad_m"], 4),
                    "coverage_pct": round(q["coverage_pct"], 1)},
        "measurements": rows}, ensure_ascii=False, indent=1), encoding="utf-8")

    site = {
        "version": 1, "crs": crs, "project": project,
        "grid": {"cell_m": cell, "x0": float(X0), "y0": float(Y0 + NY * cell), "width": NX, "height": NY,
                 "encoding": "float32"},
        "design": {"okd": "okd.f32", "ep": "ep.f32",
                   "outline_okd": outlines(np.isfinite(okd), X0, Y0, cell), "outline_ep": outlines(np.isfinite(ep), X0, Y0, cell),
                   "axis": [[round(x, 2), round(y, 2), round(s, 2)] for x, y, s in axis]},
        "flights": [{"id": t, "date": t, "dem": f"dem_{t}.f32", **({"mask": f"mask_{t}.u8"} if t in masks else {}),
                     **(image if t == cur else {})} for t in dates],
        "quality": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in e.items()} for e in qual],
        "objects": [],
        "measurements": "measurements.json",
    }
    (dest / "site.json").write_text(json.dumps(site, ensure_ascii=False), encoding="utf-8")

    dz = dems[cur] - dems[prev] - q["bias_m"]
    cut, fill, _ = volume(dz, foot, None)
    cutc, fillc, _ = volume(dz, foot, _mask(masks, prev, cur))
    mb = sum(f.stat().st_size for f in dest.iterdir()) / 1e6
    print(f"{prev} -> {cur}: cut {cut:,.0f} fill {fill:,.0f} m3 (clean {cutc:,.0f} / {fillc:,.0f}); "
          f"{len(rows)} bill rows; bundle {mb:.0f} MB in {dest}")
    return rows


def selftest():
    # 40 rows x 30 cols, 1 m, row 0 = south; road (OKD) in columns 12-17, subgrade (EP) 10-19, a junction leg east
    ny, nx = 40, 30
    okd = np.full((ny, nx), np.nan); ep = np.full((ny, nx), np.nan)
    ep[:, 10:20] = 100.0; okd[:, 12:18] = 100.5
    okd[18:22, 18:30] = 100.5; ep[18:22, 18:30] = 100.0            # junction leg, 12 m long
    foot = np.isfinite(okd) | np.isfinite(ep)
    ground = np.full((ny, nx), 99.0)
    first = np.where(foot, 99.0, ground)                            # everything below EP
    prev = np.where(foot, 100.0, ground)                            # at EP
    cur = np.where(np.isfinite(okd), 100.5, prev)                   # road top where road
    cur[30:33, 13:16] += 3.0                                        # a machine on the road

    # (a) raster rows flipped north-first, no data kept as NaN
    q = to_f32(np.array([[100.004, np.nan], [99.996, 0.0]]))
    assert q.dtype == np.dtype("<f4") and np.isnan(q[1, 1]) and q[0, 0] == np.float32(99.996)

    # (b) axis from the north end, stations increasing southwards, ~ road length
    axis = axis_from_okd(okd, 0.0, 0.0, 1.0)
    assert axis[0, 1] > axis[-1, 1], "axis must run north to south"
    assert np.all(np.diff(axis[:, 2]) > 0) and abs(axis[-1, 2] - (ny - 1)) <= 2, axis[-1, 2]

    # (c) sections + remainder add up to the footprint total, per item
    masks = {CURRENT: machine_mask(cur, okd, ep, first)}
    assert masks[CURRENT].sum() == 9, masks[CURRENT].sum()
    dems = {FIRST: first, PREVIOUS: prev, CURRENT: cur}
    rows = measurements(dems, okd, ep, axis, masks, 0.0, 0.0, 1.0, section_m=10.0, max_offset=8.0)
    total = item_quantities(foot, dems, okd, ep, masks)
    for oz, (prv, cum) in total.items():
        s_cum = sum(r["qty_cumulative"] for r in rows if r["oz"] == oz)
        s_prv = sum(r["qty_previous"] for r in rows if r["oz"] == oz)
        assert np.isclose(s_cum, cum, atol=0.01) and np.isclose(s_prv, prv, atol=0.01), (oz, s_cum, cum, s_prv, prv)
    assert any("Hauptachse" in r["note"] for r in rows), "junction leg must land in the remainder"
    # final at completion: every road-top cell surfaced, 1.5 m of fill there and 1 m on the subgrade-only cells
    fin = lambda oz: sum(r["qty_final"] for r in rows if r["oz"] == oz)
    n_okd, n_ep_only = np.isfinite(okd).sum(), (foot & ~np.isfinite(okd)).sum()
    assert fin("02.0040") == n_okd and fin("01.0040") == foot.sum(), (fin("02.0040"), fin("01.0040"))
    assert np.isclose(fin("01.0030"), 1.5 * n_okd + 1.0 * n_ep_only, atol=0.01) and fin("01.0020") == 0
    assert total["01.0030"][1] > 0 and total["02.0040"][1] == okd[np.isfinite(okd)].size - 9  # machine cells not at OKD

    # (d) bias of a +0.02 m shift on stable ground
    rng = np.random.default_rng(0)
    a = np.where(foot, np.nan, 99.0 + rng.normal(0, 0.01, (ny, nx)))
    b = a + 0.02 + rng.normal(0, 0.005, (ny, nx))
    qa = quality(a, b, foot)
    assert abs(qa["bias_m"] - 0.02) < 0.001 and qa["nmad_m"] < 0.02, qa
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        export(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
