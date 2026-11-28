#!/usr/bin/env python
"""Cluster frozen Utonia features into candidate segments for ONE piece (no labels needed).
Run in the Utonia venv with PYTHONPATH=<Utonia repo>.
usage: python utonia_segments.py <in.npz> <out_prefix> [--scale 0.05] [--k 10] [--res 0.2] [--model utonia]
Features: all 5 encoder stages (54+108+216+432+576 = 1386 dims), upcast to the voxel level. Each stage is z-scored, reduced to 6 PCA dims
and rescaled to equal total variance, so fine and coarse stages get an equal vote (a plain PCA of all dims is dominated by the coarse stages).
Writes <prefix>_seg.npz  : labels (ny,nx) int16 [-1 = no points], rgb (ny,nx,3) uint8, meta (json string)
       <prefix>_pointlabels.npy : cluster id per original point (int8)
"""
import argparse, json, time, numpy as np, torch, utonia
ap = argparse.ArgumentParser(); ap.add_argument('npz'); ap.add_argument('out')
ap.add_argument('--model', default='utonia'); ap.add_argument('--scale', type=float, default=0.05)
ap.add_argument('--k', type=int, default=10); ap.add_argument('--res', type=float, default=0.2); ap.add_argument('--patch', type=int, default=1024)
a = ap.parse_args()
DIMS = [54, 108, 216, 432, 576]                 # stage 1 (finest) .. stage 5, as measured on this checkpoint
utonia.utils.set_seed(0)
d = np.load(a.npz); coord0, color0, origin = d['coord'], d['color'], d['origin']
point = dict(coord=coord0.astype(np.float32), color=color0.astype(np.float32), normal=d['normal'].astype(np.float32))
model = utonia.load(a.model, repo_id='Pointcept/Utonia', custom_config=dict(enc_patch_size=[a.patch] * 5, enable_flash=False)).cuda().eval()
point = utonia.transform.default(a.scale, apply_z_positive=False)(point)
t0 = time.time()
with torch.inference_mode():
    for k in list(point.keys()):
        if isinstance(point[k], torch.Tensor): point[k] = point[k].cuda(non_blocking=True)
    point = model(point)
    while 'pooling_parent' in point.keys():       # all levels: [stage1 | stage2 | stage3 | stage4 | stage5]
        parent = point.pop('pooling_parent'); inv = point.pop('pooling_inverse')
        parent.feat = torch.cat([parent.feat, point.feat[inv]], dim=-1); point = parent
    F = point.feat; inverse = point.inverse.cpu().numpy()
    assert F.shape[1] == sum(DIMS), F.shape
    blocks, off = [], 0
    for dm in DIMS:
        X = F[:, off:off + dm].float(); off += dm
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        U, S, V = torch.pca_lowrank(X, q=6, center=False)
        Z = X @ V[:, :6]; blocks.append(Z / Z.pow(2).sum(1).mean().sqrt())
    Z = torch.cat(blocks, 1); n = Z.shape[0]; K = a.k
    g = torch.Generator(device='cuda').manual_seed(0)
    sub = Z[torch.randperm(n, generator=g, device='cuda')[:min(n, 100000)]]
    cent = sub[torch.randint(sub.shape[0], (1,), generator=g, device='cuda')]
    for _ in range(1, K):                          # k-means++ init
        d2 = torch.cdist(sub, cent).min(1).values ** 2
        cent = torch.cat([cent, sub[torch.multinomial(d2 / d2.sum(), 1, generator=g)]])
    for it in range(50):
        lab = torch.cdist(sub, cent).argmin(1)
        new = torch.stack([sub[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(K)])
        if torch.allclose(new, cent, atol=1e-5): break
        cent = new
    labels_vox = torch.cat([torch.cdist(Z[i:i + 50000], cent).argmin(1) for i in range(0, n, 50000)]).cpu().numpy()
torch.cuda.synchronize(); dt = time.time() - t0
lab_pt = labels_vox[inverse]
x, y, z = coord0[:, 0], coord0[:, 1], coord0[:, 2]; res = a.res
nx, ny = int(np.ceil(x.max() / res)) + 1, int(np.ceil(y.max() / res)) + 1
flat = ((y.max() - y) / res).astype(int) * nx + (x / res).astype(int)
cnt = np.bincount(flat * K + lab_pt, minlength=nx * ny * K).reshape(ny, nx, K)
labels = np.where(cnt.sum(2) > 0, cnt.argmax(2), -1).astype(np.int16)
cc = np.bincount(flat, minlength=nx * ny).astype(float)
rgb = np.stack([np.bincount(flat, weights=color0[:, c], minlength=nx * ny) for c in range(3)], 1) / np.maximum(cc, 1)[:, None]
rgb[cc == 0] = 18
stats = [dict(cluster=int(j), points=int((lab_pt == j).sum()), mean_z=float(z[lab_pt == j].mean()) if (lab_pt == j).any() else None,
              std_z=float(z[lab_pt == j].std()) if (lab_pt == j).any() else None) for j in range(K)]
meta = dict(scale=a.scale, k=K, res=res, nx=nx, ny=ny, n_voxels=int(n), n_points=int(len(lab_pt)), feat_dim=int(F.shape[1]),
            origin_E=float(origin[0]), top_N=float(origin[1] + y.max()), origin_Z=float(origin[2]), seconds=round(dt, 1),
            model=a.model, cluster_stats=stats)
np.savez_compressed(a.out + '_seg.npz', labels=labels, rgb=rgb.reshape(ny, nx, 3).astype(np.uint8), meta=json.dumps(meta))
np.save(a.out + '_pointlabels.npy', lab_pt.astype(np.int8))
print(json.dumps({k: v for k, v in meta.items() if k != 'cluster_stats'}))
print('cluster sizes (points):', [s_['points'] for s_ in stats]); print('SEG_DONE')
