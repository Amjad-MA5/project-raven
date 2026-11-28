"""Step 3a – point cloud headers (no point data read) -> explore/pointcloud_metadata.csv"""
import json
import sys
from pathlib import Path

import laspy
import pandas as pd

rows = []
for path in sys.argv[1:]:
    with laspy.open(path) as f:
        h = f.header
        try:
            crs = h.parse_crs()
            crs_s = f"EPSG:{crs.to_epsg()}" if crs and crs.to_epsg() else (crs.name if crs else None)
            crs_full = crs.to_wkt()[:400] if crs else None
        except Exception as e:  # noqa
            crs_s, crs_full = f"parse error: {e}", None
        dims = list(h.point_format.dimension_names)
        area = (h.maxs[0] - h.mins[0]) * (h.maxs[1] - h.mins[1])
        rows.append(dict(
            file=Path(path).name, version=str(h.version), point_format=h.point_format.id,
            point_count=h.point_count, crs=crs_s,
            min_x=h.mins[0], max_x=h.maxs[0], min_y=h.mins[1], max_y=h.maxs[1], min_z=h.mins[2], max_z=h.maxs[2],
            bbox_w_m=h.maxs[0] - h.mins[0], bbox_h_m=h.maxs[1] - h.mins[1],
            bbox_density_pts_m2=h.point_count / area,
            scales=list(h.scales), offsets=list(h.offsets),
            dims=dims, extra_dims=list(h.point_format.extra_dimension_names),
            vlrs=[v.description or type(v).__name__ for v in h.vlrs] + [v.description or type(v).__name__ for v in h.evlrs or []],
            creation=str(h.creation_date), software=h.generating_software, system_id=h.system_identifier,
            points_by_return=list(h.number_of_points_by_return)[:5],
        ))
        print(json.dumps({k: (v if not hasattr(v, "item") else v.item()) for k, v in rows[-1].items()}, indent=1, default=str))
        if crs_full:
            print("CRS WKT (head):", crs_full)
pd.DataFrame(rows).to_csv("explore/pointcloud_metadata.csv", index=False)
