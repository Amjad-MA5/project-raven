"""Stream each LAZ once: 1 m grids (count, mean z, min z) + per-file stats. Output: analysis/out/<name>.npz"""
import sys, pathlib, numpy as np, laspy

PC = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
X0, Y0, NX, NY = 389090.0, 5881750.0, 2660, 2820  # 1 m grid covering the union of all flights

for f in sorted(PC.glob("*.laz")):
    cnt = np.zeros(NX * NY, np.int32); sumz = np.zeros(NX * NY); minz = np.full(NX * NY, np.inf, np.float32)
    cls, ret, sub, gmin, gmax, rgbmax = {}, {}, [], np.inf, -np.inf, 0
    with laspy.open(f, laz_backend=laspy.LazBackend.LazrsParallel) as r:
        for p in r.chunk_iterator(5_000_000):
            x, y, z = np.asarray(p.x), np.asarray(p.y), np.asarray(p.z)
            i = ((y - Y0).astype(np.int64)) * NX + (x - X0).astype(np.int64)
            cnt += np.bincount(i, minlength=NX * NY).astype(np.int32)
            sumz += np.bincount(i, z, minlength=NX * NY)
            np.minimum.at(minz, i, z.astype(np.float32))
            for d, a in ((cls, p.classification), (ret, p.return_number)):
                u, c = np.unique(np.asarray(a), return_counts=True)
                for k, v in zip(u, c): d[int(k)] = d.get(int(k), 0) + int(v)
            g = np.asarray(p.gps_time); gmin, gmax = min(gmin, g.min()), max(gmax, g.max())
            rgbmax = max(rgbmax, int(np.asarray(p.red).max()))
            sub.append(z[::200])
    sub = np.concatenate(sub)
    occ = cnt > 0
    print(f"\n== {f.name}: {cnt.sum():,} pts, footprint {occ.sum()/1e6:.2f} km2, "
          f"median density {np.median(cnt[occ]):.0f} pts/m2")
    print(f"  z pct 0.1/5/50/95/99.9: {np.percentile(sub, [0.1, 5, 50, 95, 99.9]).round(2)}")
    print(f"  classes {cls}  returns {ret}  red max {rgbmax}  gps {gmin:.0f}..{gmax:.0f} ({(gmax-gmin)/3600:.2f} h)")
    np.savez_compressed(OUT / f"{f.stem}.npz", cnt=cnt.reshape(NY, NX), sumz=sumz.reshape(NY, NX),
                        minz=minz.reshape(NY, NX), grid=np.array([X0, Y0, NX, NY]))
