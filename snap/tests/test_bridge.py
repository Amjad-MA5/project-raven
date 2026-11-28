"""CPU test of snapweb.bridge against the real laz_loader and SNAP's own transform code (no GPU, SNAP model not run).
   python tests/test_bridge.py --loader <laz-loader dir> --snap <SNAP repo dir>"""
import argparse, json, sys, tempfile, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--loader", required=True); ap.add_argument("--snap", required=True); ap.add_argument("--out", default="test_results.json")
a = ap.parse_args()
sys.path.insert(0, a.loader); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import laspy
from laz_loader import LazSource
from snapweb import bridge as sb

res = {}
def check(name, ok, detail=""):
    res[name] = dict(ok=bool(ok), detail=str(detail)); print(("PASS " if ok else "FAIL ") + name, detail)

# ---- a synthetic corridor scene: sloped road, truck box, building box, 100 pts/m2, 8-bit colours stored as 16-bit (x257), UTM-sized coordinates
rng = np.random.default_rng(1)
W, H = 130.0, 60.0
n_ground = int(W * H * 100)
x = rng.uniform(0, W, n_ground); y = rng.uniform(0, H, n_ground); z = 0.04 * x + 0.1 * rng.standard_normal(n_ground)
col = np.tile([120, 110, 100], (n_ground, 1)).astype(float)
def box(x0, y0, w, d, h, rgb, n):
    bx = rng.uniform(x0, x0 + w, n); by = rng.uniform(y0, y0 + d, n); bz = 0.04 * x0 + rng.uniform(0, h, n)
    return bx, by, bz, np.tile(rgb, (n, 1)).astype(float)
parts = [(x, y, z, col), box(20, 20, 8, 2.5, 3, [220, 180, 20], 20000), box(90, 10, 20, 15, 8, [200, 60, 60], 60000)]
X = np.concatenate([p[0] for p in parts]); Y = np.concatenate([p[1] for p in parts]); Z = np.concatenate([p[2] for p in parts]); C = np.concatenate([p[3] for p in parts])
C = np.clip(C + rng.normal(0, 8, C.shape), 0, 255)
hdr = laspy.LasHeader(point_format=7, version="1.4"); hdr.scales = np.array([1e-4] * 3); hdr.offsets = np.array([390000.0, 5882000.0, 0.0])
las = laspy.LasData(hdr); las.x = X + 390000.0; las.y = Y + 5882000.0; las.z = Z
las.red, las.green, las.blue = ((C[:, k] * 257).astype(np.uint16) for k in range(3))
tmp = Path(tempfile.mkdtemp()); laz = tmp / "synthetic_corridor.laz"; las.write(str(laz))
print("synthetic scene:", len(X), "points,", laz.stat().st_size // 1_000_000, "MB")

src = LazSource(laz); src.build_index()
tiles = list(src.tiles(60.0, 50.0, min_points=1000))
check("loader yields several overlapping tiles", len(tiles) >= 3, f"{len(tiles)} tiles of 60 m, stride 50 m")

b = tiles[0]; t = sb.export_tile(b)
check("export: coord is tile-local float32 (not UTM)", t["coord"].dtype == np.float32 and np.abs(t["coord"]).max() < 100, f"max |coord| {np.abs(t['coord']).max():.1f} m, z min {t['coord'][:,2].min():.3f}")
check("export: colour 0..255 and 8-bit-in-16-bit detected as 0..255", 0 <= t["color"].min() and t["color"].max() <= 255 and t["rgb_scale"] == "u16", f"range {t['color'].min():.1f}..{t['color'].max():.1f}, raw max {t['rgb_raw_max']:.0f}, mode {t['rgb_scale']}")
check("export: origin + coord reproduces the file's absolute xyz to <1e-3 m", np.abs(b.xyz() - (t["coord"].astype(np.float64) + t["origin"])).max() < 1e-3,
      f"max error {np.abs(b.xyz() - (t['coord'].astype(np.float64) + t['origin'])).max():.2e} m")

st = sb.prepare_tile(t, a.snap, seed=0)
mi = st.model_input
check("prepare: keys are exactly what SNAP's demo hands the model", set(mi) == {"coord", "grid_coord", "color", "condition", "domain", "offset"}, sorted(mi))
check("prepare: offset == number of voxels (single scene)", int(mi["offset"][0]) == st.n_voxels == len(mi["coord"]), f"{st.n_points} points -> {st.n_voxels} voxels")
col_n = mi["color"].numpy(); check("prepare: colour normalised into [-1, 1] and not collapsed", col_n.min() >= -1 and col_n.max() <= 1 and col_n.std() > 0.05, f"range {col_n.min():.2f}..{col_n.max():.2f}, std {col_n.std():.2f}")
check("prepare: domain/condition strings", mi["domain"] == "Aerial" and mi["condition"] == "STPLS3D")
gc = mi["grid_coord"].numpy(); check("prepare: grid_coord are unique non-negative voxel indices", gc.min() >= 0 and len(np.unique(gc, axis=0)) == len(gc), f"max index {gc.max(0)}")
z_min = mi["coord"][:, 2].min().item()
check("prepare: z is tile-relative (lowest point ~0), xy centred", abs(z_min) < 0.5 and abs(mi["coord"][:, :2].mean().item()) < 30, f"z min {z_min:.3f}")

# inverse map
inv = st.inverse
check("inverse: one entry per original point, covers every voxel", len(inv) == st.n_points and inv.min() == 0 and inv.max() == st.n_voxels - 1 and len(np.unique(inv)) == st.n_voxels)
c32 = t["coord"].astype(np.float32).copy()
x_min, y_min, z_min_ = c32.min(axis=0); x_max, y_max, _ = c32.max(axis=0)
c32 -= [(x_min + x_max) / 2, (y_min + y_max) / 2, z_min_]                       # SNAP's CenterShift(apply_z=True), same dtype
cell = np.floor(c32 / np.array(sb.AERIAL_GRID)).astype(np.int64); cell -= cell.min(0)   # SNAP's GridSample binning
chosen = mi["grid_coord"].numpy()
order = np.argsort(inv, kind="stable"); first = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]
cs = cell[order]                                                                  # grid cell of each point, grouped by voxel id (inv covers 0..V-1, so `first` is indexed by voxel id)
one_cell_per_voxel = bool(np.all(cs == cs[first][inv[order]]))                    # every point has the same grid cell as the first point of its voxel
cells_match = np.mean(np.all(cs[first] == chosen, axis=1))
check("inverse: all points sharing a voxel id share one grid cell, and it is that voxel's grid_coord", one_cell_per_voxel and cells_match == 1.0, f"{cells_match*100:.1f}% of voxels match their grid_coord")
# shift: a voxel's model coord + shift must equal the coordinate of one real point of that voxel (within one voxel)
vox_pts = st.to_local(mi["coord"].numpy())
d = np.linalg.norm(vox_pts - t["coord"].astype(np.float64)[np.argsort(inv, kind="stable")][np.r_[0, np.flatnonzero(np.diff(np.sort(inv))) + 1]], axis=1)
check("shift: model coord + shift lands inside its own voxel (<= voxel diagonal)", d.max() <= sb.AERIAL_GRID * 3 ** 0.5 + 1e-3, f"max distance {d.max():.3f} m")

# fidelity against SNAP's own DemoDatset (same seed -> same random point per voxel)
try:
    import types, importlib
    pkg = types.ModuleType("datasets"); pkg.__path__ = [str(Path(a.snap) / "datasets")]; sys.modules["datasets"] = pkg      # skip datasets/__init__.py
    DemoDatset = importlib.import_module("datasets.demo").DemoDatset
    np.random.seed(0)
    ref = DemoDatset(domain="Aerial").process_data(t["coord"].copy(), t["color"].copy())
    same_coord = np.allclose(ref["coord"].numpy(), mi["coord"].numpy(), atol=1e-5); same_col = np.allclose(ref["color"].numpy(), mi["color"].numpy(), atol=1e-5)
    same_gc = np.array_equal(ref["grid_coord"].numpy(), mi["grid_coord"].numpy())
    check("fidelity: identical to SNAP's DemoDatset.process_data on the same tile and seed", same_coord and same_col and same_gc, f"coord {same_coord}, color {same_col}, grid_coord {same_gc}")
except Exception as e:                                                       # datasets/__init__ imports every dataset loader
    check("fidelity: identical to SNAP's DemoDatset.process_data", False, f"could not import DemoDatset here: {type(e).__name__}: {str(e)[:150]}")

# colour range guards
for name, bad, word in (("0..1 colour", t["color"] / 255.0, "0..1"), ("16-bit colour", t["color"] * 257.0, "0..255")):
    try:
        sb.prepare_tile(dict(coord=t["coord"], color=bad), a.snap); check(f"guard: {name} is rejected", False)
    except ValueError as e:
        check(f"guard: {name} is rejected", word in str(e), str(e)[:70])

# seeds + write-back
seeds = sb.grid_seed_prompts(mi["coord"].numpy(), spacing=4.0)
check("seeds: shape (M,1,3), every seed is a real voxel point", seeds.ndim == 3 and seeds.shape[1:] == (1, 3) and len(seeds) > 0 and all(np.any(np.all(np.isclose(mi["coord"].numpy(), s[0]), axis=1)) for s in seeds[:20]), f"{len(seeds)} seeds")
# fake masks: one per object box found by thresholding height above the ground plane, to exercise the scatter-back
cv = mi["coord"].numpy(); tall = (cv[:, 2] - cv[:, 2].min()) > 0
m1 = (cv[:, 2] > cv[:, 2].min() + 4.0); m2 = ~m1 & (cv[:, 0] > 0)
ids = sb.masks_to_point_ids([m1, m2], [0.9, 0.5], st.inverse)
ok = len(ids) == st.n_points and np.array_equal(ids, np.where(m1, 1, np.where(m2, 2, 0))[st.inverse])
check("write-back: per-voxel masks -> one id per original point, higher score wins", ok, f"{(ids==1).sum()} / {(ids==2).sum()} / {(ids==0).sum()} points in mask1 / mask2 / none")

# NMS: two near-identical masks + one disjoint + one empty
mA = np.zeros(1000, bool); mA[:300] = True; mB = np.zeros(1000, bool); mB[10:310] = True; mC = np.zeros(1000, bool); mC[600:700] = True; mD = np.zeros(1000, bool)
keep = sb.nms_masks([mA, mB, mC, mD], [0.8, 0.9, 0.7, 0.99])
check("nms: duplicate dropped (higher score kept), disjoint kept, empty dropped", keep == [1, 2], f"kept {keep}")
# all tiles, timing
t0 = time.time(); tot_p = tot_v = 0
for bb in tiles:
    s2 = sb.prepare_tile(sb.export_tile(bb), a.snap, seed=0); tot_p += s2.n_points; tot_v += s2.n_voxels
check("all tiles prepare without error", True, f"{len(tiles)} tiles, {tot_p:,} points -> {tot_v:,} voxels, {time.time()-t0:.1f} s total on CPU; largest tile {max(sb.prepare_tile(sb.export_tile(bb), a.snap).n_voxels for bb in tiles):,} voxels")
json.dump(res, open(a.out, "w"), indent=1)
print(f"\n{sum(v['ok'] for v in res.values())}/{len(res)} checks passed")
sys.exit(0 if all(v["ok"] for v in res.values()) else 1)
