"""Resolution sweep on one real tile: does a finer voxel grid cost what, and does it change the masks?
  pixi run -e engine python tests/grid_sweep.py --snap /root/SNAP --loader ../laz-loader --laz FILE.laz --tile 2212 \
      --ckpt NAME=PATH [--ckpt NAME2=PATH2] --grids 0.33,0.2,0.15,0.1 --out docs/grid_sweep.json
Reference = first checkpoint at the first grid. Click masks are compared on the ORIGINAL points (mask[inverse]), same world-space clicks."""
import argparse, gc, json, sys, tempfile, time
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--snap", required=True); ap.add_argument("--loader", required=True); ap.add_argument("--laz", required=True)
ap.add_argument("--tile", type=int); ap.add_argument("--size", type=float, default=60.0); ap.add_argument("--stride", type=float, default=50.0); ap.add_argument("--ckpt", action="append", required=True)
ap.add_argument("--grids", default="0.33,0.2,0.15,0.1"); ap.add_argument("--out", default="grid_sweep.json"); ap.add_argument("--no-everything", action="store_true")
a = ap.parse_args()
here = Path(__file__).resolve().parent
sys.path.insert(0, a.loader); sys.path.insert(0, str(here.parent))
import torch
from scipy.spatial import cKDTree
from laz_loader import LazSource
from snapweb import bridge, postproc
from snapweb.app import Backend
from snapweb.engine_snap import SnapEngine
src = LazSource(Path(a.laz)); assert src.index is not None, "build the index first"
grids = [float(g) for g in a.grids.split(",")]
res, ref_world, ref_masks = [], None, None
for spec in a.ckpt:
    name, path = spec.split("=", 1)
    eng = SnapEngine(a.snap, path, "Aerial", flash=False, log=lambda s: None)
    be = Backend(eng, src, a.snap, Path(tempfile.mkdtemp()), tile_size=a.size, stride=a.stride)
    be.max_voxels = 10**9                                           # measure, do not guard
    if a.tile is None:                                              # densest tile of this tiling
        tl = be.ondemand.tile_list(a.size, a.stride); cnt = {n: int(src.index.count[src.index.select(lo, hi)].sum()) for n, r, c, lo, hi in tl}; a.tile = max(cnt, key=cnt.get); print("tile", a.tile, cnt[a.tile], "points in blocks", flush=True)
    for g in grids:
        row = dict(ckpt=name, grid=g)
        be.grid_size = g
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            t0 = time.time(); ld = be.load_tile(a.tile, a.size, a.stride, log=lambda s: None); torch.cuda.synchronize()
            row.update(points=ld["n_points"], voxels=ld["n_voxels"], load_s=round(time.time() - t0, 2), peak_gpu_MB=round(torch.cuda.max_memory_allocated() / 1e6))
            sess = be.session(ld["sid"]); coord = sess.snap.model_input["coord"].numpy(); world = coord + sess.snap.shift; inv = sess.snap.inverse
            if ref_world is None:
                seeds = bridge.grid_seed_prompts(coord, spacing=6.0, min_height_range=0.5, max_seeds=16)[:, 0, :]
                ref_world = seeds + sess.snap.shift
            idx = cKDTree(world).query(ref_world)[1]; prompts = coord[idx].astype(np.float32)
            t0 = time.time(); m, tok, iou = eng.decode(prompts); torch.cuda.synchronize(); row["decode_s"] = round(time.time() - t0, 2)
            row["mean_pred_iou"] = round(float(np.mean(iou)), 3)
            pm = np.stack([mm[inv] for mm in m])                        # (prompts, original points)
            if ref_masks is None: ref_masks = pm
            u = (pm | ref_masks).sum(1); row["mean_iou_vs_ref"] = round(float(np.mean(np.where(u > 0, (pm & ref_masks).sum(1) / np.maximum(u, 1), 1.0))), 3)
            row["mean_mask_points"] = int(pm.sum(1).mean())
            if not a.no_everything:
                t0 = time.time(); M, T, I, P = postproc.segment_everything(coord, eng.decode, "Aerial"); torch.cuda.synchronize()
                row.update(everything_s=round(time.time() - t0, 1), everything_masks=int(len(M)), peak_gpu_after_everything_MB=round(torch.cuda.max_memory_allocated() / 1e6),
                           covered_frac_of_voxels=round(float(M.any(0).mean()), 3) if len(M) else 0.0)
        except torch.cuda.OutOfMemoryError as e:
            row["error"] = "CUDA out of memory"
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        print(json.dumps(row), flush=True); res.append(row)
        be.sessions.clear(); eng.point_features = None
    del eng, be; gc.collect(); torch.cuda.empty_cache()
Path(a.out).write_text(json.dumps(res, indent=1))
print("ALLDONE")
