"""A synthetic corridor scene for tests: sloped road (100 pts/m2), a 'truck' box and a 'building' box, 8-bit colours stored as 16-bit, UTM-sized offsets.
World frame (relative to OFFSET): road x 0..130, y 0..60, z = 0.04 x; TRUCK x 20..28, y 20..22.5, 3 m tall; BUILDING x 90..110, y 10..25, 8 m tall."""
from pathlib import Path
import numpy as np
import laspy

OFFSET = (390000.0, 5882000.0, 0.0)
TRUCK = dict(x=(20.0, 28.0), y=(20.0, 22.5), h=3.0, n=20000)
BUILDING = dict(x=(90.0, 110.0), y=(10.0, 25.0), h=8.0, n=60000)


def make(path, seed=1):
    rng = np.random.default_rng(seed)
    W, H = 130.0, 60.0
    ng = int(W * H * 100)
    x = rng.uniform(0, W, ng); y = rng.uniform(0, H, ng); z = 0.04 * x + 0.1 * rng.standard_normal(ng)
    col = np.tile([120, 110, 100], (ng, 1)).astype(float)
    parts = [(x, y, z, col)]
    for box, rgb in ((TRUCK, [220, 180, 20]), (BUILDING, [200, 60, 60])):
        n = box["n"]
        bx = rng.uniform(*box["x"], n); by = rng.uniform(*box["y"], n); bz = 0.04 * box["x"][0] + rng.uniform(0, box["h"], n)
        parts.append((bx, by, bz, np.tile(rgb, (n, 1)).astype(float)))
    X, Y, Z, C = (np.concatenate([p[i] for p in parts]) for i in range(4))
    C = np.clip(C + rng.normal(0, 8, C.shape), 0, 255)
    hdr = laspy.LasHeader(point_format=7, version="1.4"); hdr.scales = np.array([1e-4] * 3); hdr.offsets = np.array(OFFSET)
    las = laspy.LasData(hdr); las.x = X + OFFSET[0]; las.y = Y + OFFSET[1]; las.z = Z
    las.red, las.green, las.blue = ((C[:, k] * 257).astype(np.uint16) for k in range(3))
    path = Path(path); las.write(str(path))
    return path
