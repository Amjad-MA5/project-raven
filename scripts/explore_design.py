"""Inspect LandXML design surfaces (TIN + boundaries + breaklines).

Usage: python scripts/explore_design.py data/raw/challenges/eyes-in-the-sky/design/*.xml
Outputs: explore/design_summary.json, explore/figs/design_<name>.png, explore/figs/design_overlay.png
NOTE: LandXML stores coordinates as  Northing Easting Elevation  (Y X Z).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from lxml import etree

OUT = Path("explore")
FIGS = OUT / "figs"
FIGS.mkdir(parents=True, exist_ok=True)


def local(tag):
    return etree.QName(tag).localname


def nez(text):
    a = np.array(text.split(), dtype=float).reshape(-1, 3)
    return a[:, [1, 0, 2]]  # -> E N Z


def parse(path):
    root = etree.parse(str(path)).getroot()
    info = {"file": Path(path).name, "root_attrs": dict(root.attrib)}
    for el in root.iter():
        t = local(el.tag)
        if t == "Project":
            info["project"] = el.get("name")
        elif t == "Application":
            info["application"] = f'{el.get("name")} {el.get("version")}'
        elif t in ("CoordinateSystem",):
            info["crs"] = dict(el.attrib)
    surfaces = []
    for s in root.iter("{*}Surface"):
        sd = {"name": s.get("name"), "desc": s.get("desc")}
        ids, pts = [], []
        for p in s.iter("{*}P"):
            ids.append(int(p.get("id")))
            v = p.text.split()
            pts.append((float(v[1]), float(v[0]), float(v[2])))
        pts = np.array(pts)
        idmap = {i: k for k, i in enumerate(ids)}
        faces, invisible = [], 0
        for f in s.iter("{*}F"):
            if f.get("i") == "1":
                invisible += 1
                continue
            faces.append([idmap[int(x)] for x in f.text.split()])
        faces = np.array(faces, dtype=int).reshape(-1, 3)
        pts = pts.reshape(-1, 3)
        bnds = [(b.get("bndType"), nez(b.find("{*}PntList3D").text)) for b in s.iter("{*}Boundary")]
        brks = []
        for b in s.iter("{*}Breakline"):
            pl = b.find("{*}PntList3D")
            if pl is not None and pl.text:
                brks.append((b.get("brkType"), b.get("desc"), nez(pl.text)))
        if len(brks) and not len(pts):  # line-only "surface" (breaklines, no TIN)
            pts = np.vstack([b[2] for b in brks])
        # TIN area (planimetric) and 3D
        tri = pts[faces]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        area2d = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        brk_len = sum(np.linalg.norm(np.diff(b[2][:, :2], axis=0), axis=1).sum() for b in brks)
        sd.update(
            n_points=len(pts),
            n_faces=len(faces),
            n_faces_invisible=invisible,
            bounds_E=[pts[:, 0].min(), pts[:, 0].max()],
            bounds_N=[pts[:, 1].min(), pts[:, 1].max()],
            z_min_mean_max=[pts[:, 2].min(), pts[:, 2].mean(), pts[:, 2].max()],
            tin_area_m2=float(area2d.sum()),
            n_boundaries=len(bnds),
            boundary_types=sorted({b[0] for b in bnds}),
            n_breaklines=len(brks),
            breakline_types=sorted({str(b[0]) for b in brks}),
            breakline_descs=sorted({str(b[1]) for b in brks})[:30],
            breakline_total_length_m=float(brk_len),
            median_edge_len_m=float(np.median(np.linalg.norm(e1[:, :2], axis=1))) if len(faces) else None,
        )
        surfaces.append((sd, pts, faces, bnds, brks))
    pf = [local(c.tag) for c in root.iter("{*}PlanFeature")]
    info["n_plan_features"] = len(pf)
    return info, surfaces


def plot_surface(sd, pts, faces, bnds, brks):
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    if len(faces):
        T = mtri.Triangulation(pts[:, 0], pts[:, 1], faces)
        tc = axes[0].tripcolor(T, pts[:, 2], shading="flat", cmap="terrain")
        plt.colorbar(tc, ax=axes[0], label="design elevation [m]")
        axes[0].set_title(f'{sd["name"]} – TIN elevation ({sd["n_faces"]:,} faces)')
        axes[1].triplot(T, lw=0.1, color="0.7")
    else:
        sc = axes[0].scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], s=0.5, cmap="terrain")
        plt.colorbar(sc, ax=axes[0], label="breakline elevation [m]")
        axes[0].set_title(f'{sd["name"]} – breakline vertices (no TIN)')
    for _, b in bnds:
        axes[1].plot(b[:, 0], b[:, 1], "k-", lw=0.8)
    for _, _, b in brks:
        axes[1].plot(b[:, 0], b[:, 1], "r-", lw=0.4)
    axes[1].set_title("mesh (grey), boundaries (black), breaklines (red)")
    for a in axes:
        a.set_aspect("equal")
        a.set_xlabel("Easting [m] (EPSG:25832?)")
        a.set_ylabel("Northing [m]")
        a.ticklabel_format(useOffset=False, style="plain")
    fig.tight_layout()
    fig.savefig(FIGS / f'design_{sd["name"]}.png', dpi=130)
    plt.close(fig)


def main(paths):
    summary, all_s = [], []
    for p in paths:
        info, surfaces = parse(p)
        info["surfaces"] = [s[0] for s in surfaces]
        summary.append(info)
        for s in surfaces:
            plot_surface(*s)
            all_s.append(s)
    # overlay of footprints
    fig, ax = plt.subplots(figsize=(10, 10))
    for (sd, pts, faces, bnds, _), c in zip(all_s, ["tab:blue", "tab:orange", "tab:green"]):
        for k, (_, b) in enumerate(bnds):
            ax.plot(b[:, 0], b[:, 1], color=c, lw=1, label=sd["name"] if k == 0 else None)
    ax.set_aspect("equal"); ax.legend(); ax.ticklabel_format(useOffset=False, style="plain")
    ax.set_title("Design surface boundaries")
    fig.savefig(FIGS / "design_overlay.png", dpi=130); plt.close(fig)
    (OUT / "design_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
