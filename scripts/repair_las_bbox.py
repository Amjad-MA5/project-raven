#!/usr/bin/env python3
"""Equivalent of `lasinfo -repair_bb`: recompute the true XYZ extents of a LAS/LAZ from its points and write a
copy whose header min/max contain every point. Point data is copied byte-for-byte; only the six header doubles
change (LAS 1.4 header offsets 179..227: maxX,minX,maxY,minY,maxZ,minZ). The source file is never modified.
Each bound is padded by half a scale unit so float rounding cannot leave a point outside.
Usage: repair_las_bbox.py in.laz out.laz"""
import shutil, struct, sys
import laspy, numpy as np

src, dst = sys.argv[1], sys.argv[2]
OFFSET = 179
with laspy.open(src) as f:
    h = f.header
    sc, off = np.array(h.scales), np.array(h.offsets)
    hdr = (h.x_max, h.x_min, h.y_max, h.y_min, h.z_max, h.z_min)
    lo = np.full(3, np.iinfo(np.int64).max, dtype=np.int64); hi = np.full(3, np.iinfo(np.int64).min, dtype=np.int64)
    n = 0
    for pts in f.chunk_iterator(5_000_000):
        for k, nm in enumerate("XYZ"):
            a = np.asarray(getattr(pts, nm))
            lo[k] = min(lo[k], int(a.min())); hi[k] = max(hi[k], int(a.max()))
        n += len(pts)
assert n == h.point_count, (n, h.point_count)
tmin, tmax = lo * sc + off - sc / 2, hi * sc + off + sc / 2
new = (tmax[0], tmin[0], tmax[1], tmin[1], tmax[2], tmin[2])

with open(src, "rb") as fh:
    fh.seek(OFFSET); raw = struct.unpack("<6d", fh.read(48))
assert all(a == b for a, b in zip(raw, hdr)), ("header offsets do not match laspy header", raw, hdr)

names = ("maxX", "minX", "maxY", "minY", "maxZ", "minZ")
print(f"points streamed: {n:,} (header says {h.point_count:,}); scales={sc.tolist()}")
for nm, o, t in zip(names, hdr, new):
    print(f"  {nm}: header {o:.6f} -> repaired {t:.6f}  (delta {t - o:+.6f} m)")
shutil.copyfile(src, dst)
with open(dst, "r+b") as fh:
    fh.seek(OFFSET); fh.write(struct.pack("<6d", *new))
with laspy.open(dst) as g:                           # verify the copy reads and carries the new box
    gh = g.header
    assert gh.point_count == n and abs(gh.y_max - new[2]) < 1e-9 and abs(gh.x_min - new[1]) < 1e-9
print("wrote", dst, "- verified header + point count")
