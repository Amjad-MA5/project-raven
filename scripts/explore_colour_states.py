"""Does colour separate the geometric road states? brightness/saturation of point-cloud colour (all dates) and
ortho (2026-11-05) per geometric state class inside the design road footprint. Output: explore/figs/colour_vs_state.png, explore/colour_states.json"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, rasterio
from skimage.color import rgb2hsv
C = Path("explore/cache"); DATES = ["2025-01-22", "2026-01-15", "2026-11-05"]
S = [("asphalt", -0.05, 0.12), ("upper base", 0.12, 0.22), ("gravel top", 0.22, 0.40), ("subgrade", 0.40, 0.60), ("below subgrade", 0.60, 99)]
rd = lambda n, b=None: rasterio.open(C / n).read(b) if b else rasterio.open(C / n).read()
okd = rd("design_OKD_0.5m.tif", 1); ep = rd("design_EP_0.5m.tif", 1)
road = np.isfinite(okd) & np.isfinite(ep)
srcs = [(d, rd(f"grid_{d}_0.5m_rgb.tif"), d) for d in DATES] + [("2026-11-05", rd("ortho_0.5m_rgba.tif")[:3], "ORTHO 2026-11-05")]
fig, ax = plt.subplots(1, 4, figsize=(24, 5.5)); out = {}
for a_, (d, rgb, lab) in zip(ax, srcs):
    z = rd(f"grid_{d}_0.5m_zmean.tif", 1); dd = okd - z
    hsv = rgb2hsv(np.moveaxis(rgb, 0, -1).astype(np.uint8))
    data, names = [], []
    for n, lo, hi in S:
        m = road & np.isfinite(dd) & (dd > lo) & (dd <= hi) & (rgb.sum(0) > 0)
        if m.sum() < 400: continue
        v = hsv[..., 2][m]; s_ = hsv[..., 1][m]
        data.append(v); names.append(f"{n}\n{m.sum()*0.25/1e3:.1f}k m²")
        out.setdefault(lab, {})[n] = dict(area_m2=float(m.sum()*0.25), V_p25_p50_p75=[round(float(x),3) for x in np.percentile(v,[25,50,75])],
                                          S_median=round(float(np.median(s_)),3))
    a_.boxplot(data, tick_labels=names, showfliers=False); a_.set_title(f"{lab}: brightness (V) per geometric state"); a_.tick_params(labelsize=8); a_.set_ylim(0, 1)
fig.tight_layout(); fig.savefig("explore/figs/colour_vs_state.png", dpi=80)
Path("explore/colour_states.json").write_text(json.dumps(out, indent=1))
for k, v in out.items(): print(k, {n: (x["V_p25_p50_p75"], x["S_median"]) for n, x in v.items()})
