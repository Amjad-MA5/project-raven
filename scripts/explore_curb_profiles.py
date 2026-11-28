"""Step 7 – curb height step visible in the point cloud? Profiles across traffic-island curbs (junction NW, 2026-11-05).
Each profile = median of z in a 0.6 m wide band, sampled every 0.1 m, from the 0.1 m tile.
Output: explore/figs/curb_profiles.png, explore/curb_profiles.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

t = np.load("explore/cache/tile_junction_nw_2026-11-05.npz")
z = t["z"]; x0, y0, x1, y1 = t["box"]; r = float(t["res"])
PROFILES = {  # name: (start xy, end xy)
    "P1 W triangle island (W→E)": ((390115, 5883115), (390145, 5883115)),
    "P2 NE drop island (S→N)": ((390157, 5883110), (390157, 5883134)),
    "P3 SW drop island (S→N)": ((390130, 5883088), (390130, 5883108)),
    "P4 road edge W (W→E)": ((390098, 5883118), (390118, 5883118)),
}


def sample(p0, p1, step=0.1, half_w=0.3):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    L = np.linalg.norm(p1 - p0); u = (p1 - p0) / L; n = np.array([-u[1], u[0]])
    s = np.arange(0, L, step); out = []
    for si in s:
        vals = []
        for o in np.arange(-half_w, half_w + 1e-9, r):
            x, y = p0 + u * si + n * o
            c, rr = int((x - x0) / r), int((y1 - y) / r)
            if 0 <= rr < z.shape[0] and 0 <= c < z.shape[1] and np.isfinite(z[rr, c]):
                vals.append(z[rr, c])
        out.append((np.median(vals), np.std(vals)) if vals else (np.nan, np.nan))
    return s, np.array(out)


fig, ax = plt.subplots(len(PROFILES), 1, figsize=(12, 3.2 * len(PROFILES)))
res = {}
for a, (name, (p0, p1)) in zip(ax, PROFILES.items()):
    s, v = sample(p0, p1)
    a.plot(s, v[:, 0], "k.-", ms=2, lw=0.8)
    a.fill_between(s, v[:, 0] - v[:, 1], v[:, 0] + v[:, 1], alpha=0.25)
    # step estimate: largest jump of 1 m running medians on either side
    zz = v[:, 0]; k = 10
    jumps = [(np.nanmedian(zz[i:i + k]) - np.nanmedian(zz[i - k:i]), i) for i in range(k, len(zz) - k)]
    jmax = max(jumps, key=lambda j: abs(j[0]) if np.isfinite(j[0]) else -1)
    # noise on the flat road part: robust std of first-difference / sqrt2
    d = np.diff(zz[np.isfinite(zz)]); noise = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    res[name] = dict(max_step_m=float(jmax[0]), at_m=float(s[jmax[1]]), point_noise_m=float(noise))
    a.axvline(s[jmax[1]], color="r", ls="--", lw=0.8)
    a.set_title(f"{name}:  max step {jmax[0]*100:.1f} cm,  local noise σ≈{noise*100:.1f} cm", fontsize=10)
    a.set_ylabel("z [m]"); a.grid(alpha=0.3)
ax[-1].set_xlabel("distance along profile [m]")
fig.tight_layout(); fig.savefig("explore/figs/curb_profiles.png", dpi=110)
Path("explore/curb_profiles.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
