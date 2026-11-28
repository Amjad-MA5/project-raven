"""Reusable survey observations. Coordinates and image identity anchor a decision."""
from pathlib import Path

import geopandas as gpd
import hashlib
from shapely.geometry import shape

from raven.backend_evidence import reviewed_parts
from raven.backend_spatial import read


def observations(root,manifest,identity,registry=None):
    crs = identity["crs"]
    columns = ["site","survey","image_sha256","origin_run","origin_revision","kind","label","geometry"]
    rows = []
    if registry and Path(registry).is_file():
        inherited = gpd.read_file(registry,layer="observations")
        if inherited.crs!=crs:
            raise ValueError("Review registry CRS mismatch")
        use = ((inherited.site==identity["site"]) & (inherited.survey==identity["date"])
               & (inherited.image_sha256==identity["image_sha256"]) & (inherited.origin_run!=manifest["run_id"]))
        rows = inherited[use].to_dict("records")
    cases = read(root/manifest["artifacts"]["cases"])
    for case in cases:
        if case["component_survey"]!=identity["date"]:
            continue
        for part in reviewed_parts(case):
            geom = shape(part["geometry"])
            # A newer observation supersedes an older one only on the intersection.
            kept = []
            for prior in rows:
                if prior["kind"]!=case["kind"] or not prior["geometry"].intersects(geom):
                    kept.append(prior)
                    continue
                rem = prior["geometry"].difference(geom)
                if rem.area>1e-9:
                    kept.append({**prior,"geometry":rem})
            kept.append(dict(site=identity["site"],survey=identity["date"],image_sha256=identity["image_sha256"],
                             origin_run=manifest["run_id"],origin_revision=manifest["revision"],
                             kind=case["kind"],label=part["label"],geometry=geom))
            rows = kept
    return gpd.GeoDataFrame(rows,columns=columns,geometry="geometry",crs=crs)


def registry_path(cfg, identity):
    project = hashlib.sha256(identity["site"].encode()).hexdigest()[:16]
    return cfg.root/"data/labels/backend/native"/project/identity["date"]/(identity["image_sha256"]+".gpkg")
