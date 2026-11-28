"""First run of the REAL SNAP Aerial model through the web app's own Backend (tile -> features -> clicks, Segment Everything, text search, export).
Needs the `engine` pixi environment, a CUDA GPU and the checkpoint:

   pixi run -e engine python tests/real_engine_check.py --snap /root/SNAP --ckpt /root/SNAP/checkpoints/SNAP_Aerial.pth --loader ../laz-loader \
        [--laz K158_2026-11-05.laz [--tile N]] [--out docs/real_engine_results.json]

Without --laz it uses the synthetic corridor of tests/synth_scene.py (a sloped road, a truck-sized box, a building-sized box: clean cuboids, so a poor score there says little
about real scenes). With --laz it picks the densest 60 m tile (or --tile N). There is no ground truth for real tiles: this reports sanity checks and measurements, not accuracy."""
import argparse, base64, json, sys, tempfile, time
from collections import Counter
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--snap", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--loader", required=True)
ap.add_argument("--laz"); ap.add_argument("--tile", type=int); ap.add_argument("--size", type=float, default=60.0); ap.add_argument("--stride", type=float, default=50.0)
ap.add_argument("--dump", help="write voxels, colours and masks of this run to an .npz (for rendering)")
ap.add_argument("--flash", action="store_true", help="allow flash-attn (Ampere or newer only)"); ap.add_argument("--out", default="real_engine_results.json")
a = ap.parse_args()
here = Path(__file__).resolve().parent
sys.path.insert(0, a.loader); sys.path.insert(0, str(here.parent)); sys.path.insert(0, str(here))
import torch
from laz_loader import LazSource
from snapweb import bridge, postproc
from snapweb.app import Backend
from snapweb.engine_snap import SnapEngine

res, info = {}, {}
def check(name, ok, detail=""):
    res[name] = dict(ok=bool(ok), detail=str(detail)); print(("PASS " if ok else "FAIL ") + name, detail, flush=True)
def sync():
    torch.cuda.synchronize()

info["gpu"] = torch.cuda.get_device_name(0); info["torch"] = torch.__version__
tmp = Path(tempfile.mkdtemp())
synthetic = a.laz is None
if synthetic:
    import synth_scene as S
    laz = S.make(tmp / "scene.laz")
else:
    laz = Path(a.laz)
src = LazSource(laz)
if src.index is None:
    t0 = time.time(); src.build_index(); info["index_build_s"] = round(time.time() - t0, 1)
t0 = time.time()
eng = SnapEngine(a.snap, a.ckpt, "Aerial", flash=True if a.flash else False, log=print)
info["engine_load_s"] = round(time.time() - t0, 1)
rep = eng.checkpoint_report; info["checkpoint"] = {k: v for k, v in rep.items() if k != "missing_examples"}
check("checkpoint: every model key found (extra checkpoint tensors are reported, not an error)", rep["missing"] == 0, f"{rep['missing']} of {rep['total']} model keys missing; {rep['unexpected']} checkpoint tensors the released model code does not define: {rep.get('unexpected_modules')}")
backend = Backend(eng, src, a.snap, tmp / "exports", tile_size=a.size, stride=a.stride)

# ---- pick a tile -----------------------------------------------------------------------------------------------------------------------------
tl = backend.ondemand.tile_list(a.size, a.stride)
idx = src.index
counts = {n: int(idx.count[idx.select(lo, hi)].sum()) for n, r, c, lo, hi in tl}
n = a.tile if a.tile is not None else (0 if synthetic else max(counts, key=counts.get))
info["tile"] = dict(n=n, candidates=len(tl), index_points_in_blocks=counts[n])
t0 = time.time(); ld = backend.load_tile(n, a.size, a.stride, log=print); sync(); info["load_tile_s"] = round(time.time() - t0, 1)
sid = ld["sid"]; sess = backend.session(sid)
tile = sess.tile; info["points"] = ld["n_points"]; info["voxels"] = ld["n_voxels"]
info["rgb_raw_max"] = tile["rgb_raw_max"]; info["rgb_scale_detected"] = tile["rgb_scale"]
col = tile["color"]; info["color_mean_rgb_0_255"] = [round(float(v), 1) for v in col.mean(0)]; info["color_std"] = round(float(col.std()), 1)
info["gpu_mem_after_features_MB"] = round(torch.cuda.max_memory_allocated() / 1e6)
coord = sess.snap.model_input["coord"].numpy()
check("tile: features extracted on the GPU, voxel count in a plausible range", 5_000 < ld["n_voxels"] < 400_000, f"{ld['n_points']:,} points -> {ld['n_voxels']:,} voxels, load+backbone {info['load_tile_s']} s, peak GPU {info['gpu_mem_after_features_MB']} MB")
pf = eng.point_features
check("backbone: one finite feature row per voxel", pf is not None and pf["feat"].shape[0] == ld["n_voxels"] and bool(torch.isfinite(pf["feat"]).all()), f"feat {tuple(pf['feat'].shape)}")

# ---- decode: determinism, shapes, self-consistency of prompts -------------------------------------------------------------------------------
seeds = bridge.grid_seed_prompts(coord, spacing=6.0, min_height_range=0.5, max_seeds=24)[:, 0, :]
if len(seeds) < 4:
    seeds = coord[np.random.default_rng(0).choice(len(coord), 12, replace=False)]
t0 = time.time(); m1, t1, i1 = eng.decode(seeds); sync(); dt = time.time() - t0
m2, t2, i2 = eng.decode(seeds)
check("decode: shapes and dtypes", m1.shape == (len(seeds), ld["n_voxels"]) and m1.dtype == bool and t1.shape == (len(seeds), 512) and i1.shape == (len(seeds),), f"{len(seeds)} prompts -> masks {m1.shape}, tokens {t1.shape}, {dt:.2f} s")
check("decode: finite outputs", bool(np.isfinite(t1).all() and np.isfinite(i1).all()), f"iou range {float(i1.min()):.3f}..{float(i1.max()):.3f}")
check("decode: deterministic (same prompts twice -> identical masks)", bool(np.array_equal(m1, m2)) and bool(np.allclose(i1, i2, atol=1e-5)))
from scipy.spatial import cKDTree
near = cKDTree(coord).query(seeds)[1]
inside = float(np.mean(m1[np.arange(len(seeds)), near]))
sizes = m1.sum(1)
check("decode: a click's mask contains the clicked voxel (frame/coordinate sanity)", inside >= 0.7, f"{inside * 100:.0f}% of {len(seeds)} prompts; mask sizes median {int(np.median(sizes))}, min {int(sizes.min())}, max {int(sizes.max())} voxels")
info["click_masks"] = dict(prompts=len(seeds), contains_clicked_voxel=round(inside, 3), sizes_voxels=[int(v) for v in sorted(sizes)], decode_s=round(dt, 2))
labs = eng.classify(t1); info["click_labels"] = dict(Counter(l for l, _ in labs))

# ---- through the backend (what the browser calls) ----------------------------------------------------------------------------------------------
objs = backend.segment(sid, [[s.tolist()] for s in seeds[:3]])
check("backend.segment: one object per click set with label, iou and voxel ids", len(objs) == 3 and all(o["n"] > 0 and o["label"] in eng.labels for o in objs), "; ".join(f"{o['label']} iou {o['iou']:.2f} n {o['n']}" for o in objs))
logs = []
t0 = time.time(); ev = backend.everything(sid, log=lambda s: (logs.append(s), print("  ", s, flush=True))); sync(); info["everything_s"] = round(time.time() - t0, 1)
E = ev["objects"]
info["everything"] = dict(gui_thresholds=True, masks=len(E), labels=dict(Counter(o["label"] for o in E)), sizes_voxels=sorted(int(o["n"]) for o in E)[::-1][:15], log=logs)
if not E:                                                                     # the GUI would print "Could not generate any masks."; look at what the model does below its 0.5 bar
    logs2 = []
    ev = backend.everything(sid, {"iou_thresh": 0.0}, log=lambda s: (logs2.append(s), print("  [iou_thresh=0]", s, flush=True)))
    E = ev["objects"]
    info["everything_iou0"] = dict(masks=len(E), labels=dict(Counter(o["label"] for o in E)), predicted_iou=sorted(round(float(o["iou"]), 2) for o in E), log=logs2)
cov = np.zeros(ld["n_voxels"], bool)
for o in E:
    cov[np.frombuffer(base64.b64decode(o["idx"]), dtype="<i4")] = True
info["everything"]["voxels_covered_pct_of_masks_used_below"] = round(float(cov.mean()) * 100, 1)
check("segment everything: runs end to end (no exception)", True, f"GUI thresholds: {info['everything']['masks']} masks; masks used below: {len(E)}" + ("" if info["everything"]["masks"] else " (rerun with min predicted IoU 0: the model predicts IoU below the GUI's 0.5 for every proposal)") + f"; labels {info['everything_iou0']['labels'] if 'everything_iou0' in info else info['everything']['labels']}; {info['everything_s']} s first pass")

# ---- text search -------------------------------------------------------------------------------------------------------------------------------
tx = {}
for q in ("truck", "building", "car", "tree", "ground", "road", "excavator", "stockpile", "power line"):
    r = backend.text(sid, q, topk=3)
    tx[q] = [(x["label"], x["similarity"]) for x in r["results"]]
info["text_search_top3"] = tx
sims = [v[0][1] for v in tx.values()]
check("text search: returns ranked masks with finite similarities for every query", len(tx) == 9 and len(E) > 0 and all(np.isfinite(s) for s in sims), "; ".join(f"{q}: {v[0][0]} {v[0][1]:.2f}" for q, v in tx.items()))

# ---- export -------------------------------------------------------------------------------------------------------------------------------------
exp = backend.export(sid, [{"id": o["id"]} for o in E]) if E else dict(files=[], instances=0, points_labelled=0, points=ld["n_points"])
npz = np.load(backend.export_dir / exp["files"][0]) if E else dict(instance_id=np.zeros(ld["n_points"], np.int32))
check("export: one instance id per original point, ids 0..K", len(npz["instance_id"]) == ld["n_points"] and int(npz["instance_id"].max()) == len(E), f"{exp['points_labelled']:,} of {exp['points']:,} points labelled, {exp['instances']} instances")

# ---- synthetic scene only: the geometry is known ------------------------------------------------------------------------------------------------
if synthetic:
    org = tile["origin"] + sess.snap.shift
    world = coord.astype(np.float64) + org - np.array(S.OFFSET)
    tk = S.TRUCK
    foot = (world[:, 0] > tk["x"][0] - .3) & (world[:, 0] < tk["x"][1] + .3) & (world[:, 1] > tk["y"][0] - .3) & (world[:, 1] < tk["y"][1] + .3)
    gt = foot & (world[:, 2] - 0.04 * world[:, 0] > 0.5)
    top = np.flatnonzero(gt)[np.argmax(world[gt, 2])]
    m, tok, iou = eng.decode(coord[top][None])
    inter = float((m[0] & gt).sum()); uni = float((m[0] | gt).sum())
    lab = eng.classify(tok)[0]
    info["synthetic_truck_click"] = dict(gt_voxels=int(gt.sum()), mask_voxels=int(m[0].sum()), iou_vs_box=round(inter / max(uni, 1), 3), label=lab[0], label_cos=round(lab[1], 3), pred_iou=float(iou[0]))
    print("synthetic truck click (information only, clean cuboids):", info["synthetic_truck_click"], flush=True)

if a.dump:
    inst = np.zeros(ld["n_voxels"], np.int16); best = np.full(ld["n_voxels"], -1.0)
    for k, o in enumerate(E, start=1):                                        # overlaps: the mask with the higher predicted IoU wins, as in the export
        ii = np.frombuffer(base64.b64decode(o["idx"]), dtype="<i4"); win = o["iou"] > best[ii]; inst[ii[win]] = k; best[ii[win]] = o["iou"]
    np.savez_compressed(a.dump, coord=coord, color=sess.snap.model_input["color"].numpy(), inst=inst, labels=np.array([o["label"] for o in E]), ious=np.array([o["iou"] for o in E]),
                        sizes=np.array([o["n"] for o in E]), seeds=seeds, click_masks=np.packbits(m1, axis=1), click_labels=np.array([l for l, _ in labs]), click_iou=i1, n_vox=ld["n_voxels"],
                        tile=n, origin=tile["origin"] + sess.snap.shift)
    print("dumped", a.dump, flush=True)

json.dump(dict(checks=res, info=info), open(a.out, "w"), indent=1, default=str)
print(f"\n{sum(v['ok'] for v in res.values())}/{len(res)} checks passed"); sys.exit(0 if all(v["ok"] for v in res.values()) else 1)
