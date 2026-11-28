"""Aggregate the georeferenced evidence rasters into 100 m survey squares."""
import json

import numpy as np
import rasterio
from pyproj import Transformer


def survey_squares(report, out, size_m=100):
    """Return workbook rows and write the same quantities to an offline GIS layer."""
    layers = report["design"]["layers"]
    measures = {"fill_m3": "change_earthworks", "cut_m3": "cut_billable_depth",
                **{band["name"] + "_m3": "change_" + band["name"] for band in layers},
                "topsoil_m3": "change_topsoil", "finished_m2": "newly_finished_road",
                "cut_review_m3": "cut_pending_review"}
    transform = Transformer.from_crs(report["grid"]["crs"], "EPSG:4326", always_xy=True)
    features, rows = [], []
    for interval in report["intervals"]:
        counts = {}
        suffix = interval.replace("->", "_") + ".tif"
        for key, stem in measures.items():
            with rasterio.open(out / "rasters" / f"{stem}_{suffix}") as ds:
                z = ds.read(1)
                valid = np.isfinite(z) & (z > 0)
                if ds.nodata is not None:
                    valid &= z != ds.nodata
                r, c = np.nonzero(valid)
                tr = ds.transform
                # Pipeline outputs share a north-up metric grid. Bin cell centres.
                east = np.floor((tr.c + (c + .5) * tr.a) / size_m).astype(np.int64)
                north = np.floor((tr.f + (r + .5) * tr.e) / size_m).astype(np.int64)
                tiles, inverse = np.unique(np.column_stack((east, north)), axis=0, return_inverse=True)
                sums = np.bincount(inverse.ravel(), weights=z[r, c].astype(float) * abs(tr.a * tr.e))
                for (e, n), total in zip(tiles, sums):
                    counts.setdefault((int(e)*size_m, int(n)*size_m), {})[key] = float(total)
        for (e, n), values in sorted(counts.items()):
            values = {key: values.get(key, 0.) for key in measures}
            xs = [e, e+size_m, e+size_m, e, e]
            ys = [n, n, n+size_m, n+size_m, n]
            lon, lat = transform.transform(xs, ys)
            features.append(dict(type="Feature", geometry=dict(type="Polygon", coordinates=[list(zip(lon,lat))]),
                                 properties=dict(interval=interval, east_m=e, north_m=n, **values)))
            rows.append([interval, e, n, *values.values()])
    (out / "survey_squares.geojson").write_text(json.dumps(dict(type="FeatureCollection", features=features),
                                                          allow_nan=False))
    return list(measures), rows
