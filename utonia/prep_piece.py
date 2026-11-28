#!/usr/bin/env python
"""Build Utonia input arrays from a LAZ piece with PDAL.   Run in the pixi env (has python-pdal).
usage: python prep_piece.py <piece.laz> <out.npz> [--knn 16]
Writes coord (m, local origin = min corner), color (0-255), normal (unit, flipped to point up), origin (E,N,Z of the min corner).
"""
import argparse, json, numpy as np, pdal
ap = argparse.ArgumentParser(); ap.add_argument('laz'); ap.add_argument('out'); ap.add_argument('--knn', type=int, default=16)
a = ap.parse_args()
pipe = pdal.Pipeline(json.dumps([{"type": "readers.las", "filename": a.laz}, {"type": "filters.normal", "knn": a.knn}]))
n = pipe.execute(); p = pipe.arrays[0]
origin = np.array([p["X"].min(), p["Y"].min(), p["Z"].min()])
coord = np.stack([p["X"] - origin[0], p["Y"] - origin[1], p["Z"] - origin[2]], 1).astype(np.float32)
color = np.stack([p["Red"], p["Green"], p["Blue"]], 1).astype(np.float32)
if color.max() > 255: color = color / 256.0
normal = np.stack([p["NormalX"], p["NormalY"], p["NormalZ"]], 1).astype(np.float32)
flip = normal[:, 2] < 0; normal[flip] *= -1
np.savez(a.out, coord=coord, color=color, normal=normal, origin=origin)
print(f"points {n} | extent x {coord[:,0].max():.1f} y {coord[:,1].max():.1f} z {coord[:,2].max():.1f} m | color {color.min():.0f}-{color.max():.0f} "
      f"| normals flipped up {flip.mean()*100:.1f}% | mean |nz| {np.abs(normal[:,2]).mean():.2f} | NaN normals {int(np.isnan(normal).any(1).sum())}")
