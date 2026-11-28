"""Step 3b – one chunked pass over a point cloud:
  * bins all points into a COMMON grid (same for every flight) -> GeoTIFFs in explore/cache/
      zmax (DSM-like), zmin, zmean, count, rgb mean
  * dimension statistics (classification histogram, intensity, gps_time, RGB bit depth)
  * random sample of points -> explore/cache/sample_<date>.npz
Usage: python scripts/explore_pc_grid.py <file.laz> [res_m]
"""
import json
import re
import sys
import time
from pathlib import Path

import laspy
import numpy as np
import rasterio
from rasterio.transform import from_origin

# common grid = union bbox of all three flights, snapped to 1 m
X0, Y1 = 389098.0, 5884564.0
X1, Y0 = 391740.0, 5881754.0
CRS = "EPSG:25832"
SAMPLE_FRAC = 0.02
CACHE = Path("explore/cache")
CACHE.mkdir(parents=True, exist_ok=True)


def main(path, res=0.5):
    date = re.search(r"(\d{4}-\d{2}-\d{2})", path).group(1)
    W, H = int(round((X1 - X0) / res)), int(round((Y1 - Y0) / res))
    n = W * H
    zmax = np.full(n, -np.inf, np.float32)
    zmin = np.full(n, np.inf, np.float32)
    zsum = np.zeros(n, np.float64)
    cnt = np.zeros(n, np.uint32)
    rgbsum = np.zeros((3, n), np.float64)
    cls_hist = np.zeros(256, np.int64)
    stats = dict(int_min=np.inf, int_max=-np.inf, t_min=np.inf, t_max=-np.inf, rgb_max=0, user_data=set(), psid=set())
    samples = []
    rng = np.random.default_rng(0)
    t0 = time.time()
    total = 0
    with laspy.open(path, laz_backend=laspy.LazBackend.LazrsParallel) as f:
        N = f.header.point_count
        for ch in f.chunk_iterator(10_000_000):
            x, y, z = np.asarray(ch.x), np.asarray(ch.y), np.asarray(ch.z, dtype=np.float32)
            col = ((x - X0) / res).astype(np.int64)
            row = ((Y1 - y) / res).astype(np.int64)
            ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
            idx = row[ok] * W + col[ok]
            zz = z[ok]
            np.maximum.at(zmax, idx, zz)
            np.minimum.at(zmin, idx, zz)
            zsum += np.bincount(idx, weights=zz, minlength=n)
            cnt += np.bincount(idx, minlength=n).astype(np.uint32)
            r, g, b = (np.asarray(ch.red)[ok], np.asarray(ch.green)[ok], np.asarray(ch.blue)[ok])
            for k, c in enumerate((r, g, b)):
                rgbsum[k] += np.bincount(idx, weights=c, minlength=n)
            cls_hist += np.bincount(np.asarray(ch.classification), minlength=256)
            it = np.asarray(ch.intensity); gt = np.asarray(ch.gps_time)
            stats["int_min"] = min(stats["int_min"], it.min()); stats["int_max"] = max(stats["int_max"], it.max())
            stats["t_min"] = min(stats["t_min"], gt.min()); stats["t_max"] = max(stats["t_max"], gt.max())
            stats["rgb_max"] = max(stats["rgb_max"], int(max(r.max(), g.max(), b.max())))
            stats["user_data"].update(np.unique(np.asarray(ch.user_data)).tolist()[:20])
            stats["psid"].update(np.unique(np.asarray(ch.point_source_id)).tolist()[:50])
            m = rng.random(len(x)) < SAMPLE_FRAC
            samples.append(np.column_stack([x[m], y[m], z[m], r[m] if False else np.asarray(ch.red)[m],
                                            np.asarray(ch.green)[m], np.asarray(ch.blue)[m],
                                            np.asarray(ch.classification)[m]]))
            total += len(x)
            print(f"{date}: {total/1e6:7.1f} / {N/1e6:.1f} M pts  {time.time()-t0:6.0f}s", flush=True)

    valid = cnt > 0
    zmean = np.full(n, np.nan, np.float32)
    zmean[valid] = (zsum[valid] / cnt[valid]).astype(np.float32)
    zmax[~valid] = np.nan
    zmin[~valid] = np.nan
    rgb_scale = 257.0 if stats["rgb_max"] > 255 else 1.0
    rgb = np.zeros((3, n), np.uint8)
    rgb[:, valid] = np.clip(rgbsum[:, valid] / cnt[valid] / rgb_scale, 0, 255).astype(np.uint8)

    tr = from_origin(X0, Y1, res, res)
    prof = dict(driver="GTiff", width=W, height=H, crs=CRS, transform=tr, compress="deflate", tiled=True)
    tag = f"{date}_{res:g}m"
    for name, arr in [("zmax", zmax), ("zmin", zmin), ("zmean", zmean)]:
        with rasterio.open(CACHE / f"grid_{tag}_{name}.tif", "w", count=1, dtype="float32", nodata=np.nan, **prof) as d:
            d.write(arr.reshape(H, W), 1)
    with rasterio.open(CACHE / f"grid_{tag}_count.tif", "w", count=1, dtype="uint32", nodata=0, **prof) as d:
        d.write(cnt.reshape(H, W), 1)
    with rasterio.open(CACHE / f"grid_{tag}_rgb.tif", "w", count=3, dtype="uint8", **prof) as d:
        d.write(rgb.reshape(3, H, W))
    np.savez_compressed(CACHE / f"sample_{date}.npz", pts=np.vstack(samples))

    covered_m2 = valid.sum() * res * res
    out = dict(
        file=Path(path).name, date=date, points=int(total), grid_res_m=res,
        covered_area_m2=float(covered_m2), density_pts_m2_on_covered=float(total / covered_m2),
        median_pts_per_cell=float(np.median(cnt[valid])),
        classification_hist={int(k): int(v) for k, v in enumerate(cls_hist) if v},
        intensity_range=[float(stats["int_min"]), float(stats["int_max"])],
        gps_time_range=[float(stats["t_min"]), float(stats["t_max"])],
        gps_time_span_h=float((stats["t_max"] - stats["t_min"]) / 3600),
        rgb_max=stats["rgb_max"], user_data_values=sorted(stats["user_data"])[:20],
        point_source_ids=sorted(stats["psid"])[:50],
        z_percentiles_cells=[float(v) for v in np.nanpercentile(zmean[valid], [0.1, 1, 50, 99, 99.9])],
        seconds=time.time() - t0,
    )
    (CACHE / f"pcstats_{date}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.5)
