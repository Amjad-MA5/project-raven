#!/usr/bin/env python
"""Frozen Utonia features for one piece + a PCA picture.   Run in the Utonia venv with PYTHONPATH=<Utonia repo>.
usage: python utonia_features.py <in.npz> <out_prefix> [--model utonia|utonia_small|utonia_tiny] [--scale 0.2]
FlashAttention is OFF (T4 is pre-Ampere), exactly as the repo's own demo does when flash_attn is missing.
Saves <prefix>_feat.npy (n_voxels x D, float16), <prefix>_inverse.npy (point -> voxel), <prefix>_meta.json, <prefix>_pca.png
"""
import argparse, json, time, numpy as np, torch, utonia
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('npz'); ap.add_argument('out')
ap.add_argument('--model', default='utonia'); ap.add_argument('--scale', type=float, default=0.2); ap.add_argument('--patch', type=int, default=1024)
ap.add_argument('--levels', type=int, default=4, help='unpooling levels concatenated: 2 = demo visualisation (3 deepest stages), 4 = all 5 stages')
a = ap.parse_args()
utonia.utils.set_seed(0)
d = np.load(a.npz)
point = dict(coord=d['coord'].astype(np.float32), color=d['color'].astype(np.float32), normal=d['normal'].astype(np.float32))
coord0, color0 = point['coord'].copy(), point['color'].copy() / 255.0
model = utonia.load(a.model, repo_id='Pointcept/Utonia', custom_config=dict(enc_patch_size=[a.patch] * 5, enable_flash=False)).cuda().eval()
point = utonia.transform.default(a.scale, apply_z_positive=False)(point)
torch.cuda.reset_peak_memory_stats(); t0 = time.time()
with torch.inference_mode():
    for k in point.keys():
        if isinstance(point[k], torch.Tensor): point[k] = point[k].cuda(non_blocking=True)
    point = model(point)
    for _ in range(a.levels):                            # demo/7_pca_outdoor.py uses 2 (visualisation); its comment says 4 = all levels for quantitative use
        parent = point.pop('pooling_parent'); inv = point.pop('pooling_inverse')
        parent.feat = torch.cat([parent.feat, point.feat[inv]], dim=-1); point = parent
    while 'pooling_parent' in point.keys():
        parent = point.pop('pooling_parent'); inv = point.pop('pooling_inverse')
        parent.feat = point.feat[inv]; point = parent
    f = point.feat.float()
    c = f - f.mean(0, keepdim=True)
    U, S, V = torch.pca_lowrank(c, q=3, center=False); pc = c @ V[:, :3]
    lo, hi = torch.quantile(pc, 0.02, dim=0), torch.quantile(pc, 0.98, dim=0)
    pca = ((pc - lo) / (hi - lo)).clamp(0, 1)
torch.cuda.synchronize(); dt = time.time() - t0
inverse = point.inverse.cpu().numpy()
np.save(a.out + '_feat.npy', f.cpu().numpy().astype(np.float16)); np.save(a.out + '_inverse.npy', inverse.astype(np.int32))
n_pts, n_vox, D = coord0.shape[0], f.shape[0], f.shape[1]
meta = dict(model=a.model, scale=a.scale, n_points=int(n_pts), n_voxels=int(n_vox), feat_dim=int(D), seconds=round(dt, 2),
            peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), est_voxel_m=round(0.01 / a.scale, 4))
json.dump(meta, open(a.out + '_meta.json', 'w')); print(json.dumps(meta))
# top-down rasters (0.3 m cells): original RGB | PCA of features
res = 0.3; x, y = coord0[:, 0], coord0[:, 1]
nx, ny = int(np.ceil(x.max() / res)) + 1, int(np.ceil(y.max() / res)) + 1
ix, iy = (x / res).astype(int), ((y.max() - y) / res).astype(int); fl = iy * nx + ix
cnt = np.bincount(fl, minlength=nx * ny).astype(float)
def raster(col):
    out = np.stack([np.bincount(fl, weights=col[:, k], minlength=nx * ny) for k in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    out[cnt == 0] = 0.07
    return (np.clip(out.reshape(ny, nx, 3), 0, 1) * 255).astype(np.uint8)
pca_pt = pca.cpu().numpy()[inverse]
img = np.concatenate([raster(color0), raster(pca_pt)], 1)
Image.fromarray(img).resize((img.shape[1] * 3 // 2, img.shape[0] * 3 // 2), Image.NEAREST).save(a.out + '_pca.png')
print('saved', a.out + '_pca.png', img.shape)
