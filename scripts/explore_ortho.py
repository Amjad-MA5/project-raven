"""Step 2 – orthophoto metadata + thumbnail.
Works on the local file, or streamed from HF (gated) via GDAL /vsicurl with the HF token if the local file is missing.
Outputs: explore/raster_metadata.csv, explore/figs/ortho_2026-11-05_thumb.png
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling

LOCAL = Path("data/raw/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif")
URL = "/vsicurl/https://huggingface.co/datasets/ctrl-rwth/hackathon-2026/resolve/main/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif"


def open_ortho():
    if LOCAL.exists():
        return rasterio.open(LOCAL), "local"
    tok = (Path.home() / ".cache/huggingface/token").read_text().strip()
    env = rasterio.Env(GDAL_HTTP_HEADERS=f"Authorization: Bearer {tok}", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                       CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                       VSI_CACHE="TRUE", VSI_CACHE_SIZE="200000000")
    env.__enter__()
    return rasterio.open(URL), "streamed"


def main():
    src, mode = open_ortho()
    with src:
        p = src.profile
        md = dict(file="K158_2026-11-05.tif", access=mode, crs=str(src.crs), width=src.width, height=src.height,
                  res_x=src.res[0], res_y=src.res[1], bounds=tuple(src.bounds), count=src.count, dtypes=src.dtypes[0],
                  nodata=src.nodata, colorinterp=[c.name for c in src.colorinterp],
                  compression=str(src.compression), tiled=p.get("tiled"), blockxsize=p.get("blockxsize"),
                  overviews=src.overviews(1), mask_flags=[str(f) for f in src.mask_flag_enums[0]],
                  tags=src.tags(), interleave=str(src.interleaving))
        for k, v in md.items():
            print(f"{k}: {v}")
        pd.DataFrame([md]).to_csv("explore/raster_metadata.csv", index=False)
        scale = 2000 / max(src.width, src.height)
        out = (src.count, int(src.height * scale), int(src.width * scale))
        arr = src.read(out_shape=out, resampling=Resampling.average)
        np.save("explore/cache/ortho_thumb.npy", arr)
        b = src.bounds
    rgb = np.moveaxis(arr[:3], 0, -1)
    alpha = arr[3] if arr.shape[0] == 4 else None
    fig, ax = plt.subplots(figsize=(14, 14))
    ax.imshow(rgb, extent=[b.left, b.right, b.bottom, b.top])
    ax.set_title(f"Ortho 2026-11-05 ({md['res_x']*100:.1f} cm/px, {md['width']}×{md['height']}) – decimated to {out[2]}×{out[1]}")
    ax.ticklabel_format(useOffset=False, style="plain")
    fig.tight_layout(); fig.savefig("explore/figs/ortho_2026-11-05_thumb.png", dpi=110)
    if alpha is not None:
        print("alpha valid fraction (thumb):", float((alpha > 0).mean()), " valid area km2 ≈",
              float((alpha > 0).mean() * (b.right - b.left) * (b.top - b.bottom) / 1e6))


if __name__ == "__main__":
    main()
