"""CPU stand-in for SnapEngine, for testing the web app (API, session logic, UI) without a GPU. It is NOT SNAP and says so in its name and in the UI.

Geometry heuristics instead of a network: height above the lowest point of each 3 m cell splits ground from objects, connected components of the 0.33 m
occupancy grid are the instances, and each component gets a class from its height. Same interface and shapes as SnapEngine."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

CLASSES = ["ground", "vehicle", "building", "vegetation"]
WORDS = {"ground": ("ground", "road", "asphalt", "terrain", "surface", "floor"), "vehicle": ("vehicle", "truck", "car", "machine", "excavator", "roller", "van"),
         "building": ("building", "house", "roof", "structure", "shed"), "vegetation": ("tree", "vegetation", "bush", "grass", "plant")}


def _onehot(i, d=16):
    v = np.zeros(d, dtype=np.float32); v[i] = 1.0
    return v


class MockEngine:
    name = "mock"
    labels = CLASSES

    def __init__(self, domain="Aerial", grid=0.33, log=print, **_):
        self.domain, self.grid, self.log = domain, grid, log
        self.coord = None

    def set_tile(self, model_input):
        c = model_input["coord"].numpy().astype(np.float64) if hasattr(model_input["coord"], "numpy") else np.asarray(model_input["coord"], dtype=np.float64)
        self.coord = c
        cell = np.floor((c[:, :2] - c[:, :2].min(0)) / 3.0).astype(np.int64)
        key = cell[:, 0] * (cell[:, 1].max() + 1) + cell[:, 1]
        zmin = np.full(key.max() + 1, np.inf); np.minimum.at(zmin, key, c[:, 2])
        obj = (c[:, 2] - zmin[key]) > 1.0              # road noise + slope inside a 3 m cell stays below ~0.8 m
        g = np.floor((c - c.min(0)) / self.grid).astype(np.int64)
        shape = tuple(g.max(0) + 1)
        comp = np.zeros(len(c), dtype=np.int64)
        offset = 0
        self.cls = {}
        for flag in (False, True):
            occ = np.zeros(shape, dtype=bool); sel = obj == flag
            occ[tuple(g[sel].T)] = True
            lab, n = ndimage.label(occ, structure=np.ones((3, 3, 3)))
            comp[sel] = lab[tuple(g[sel].T)] + offset
            for k in range(1, n + 1):
                m = comp == (k + offset)
                h = np.ptp(c[m, 2]); size = int(m.sum())
                self.cls[k + offset] = 0 if not flag else (2 if h > 5 or size > 20000 else 1)
            offset += n
        self.comp = comp
        self.tree = cKDTree(c)

    def decode(self, prompts):
        prompts = np.asarray(prompts, dtype=np.float64).reshape(-1, 3)
        _, idx = self.tree.query(prompts)
        masks = np.stack([self.comp == self.comp[i] for i in idx]) if len(idx) else np.zeros((0, len(self.coord)), bool)
        tokens = np.stack([_onehot(self.cls[self.comp[i]]) for i in idx]) if len(idx) else np.zeros((0, 16), np.float32)
        return masks, tokens, np.full(len(idx), 0.9, dtype=np.float32)

    def embed_text(self, text):
        t = text.lower()
        for i, c in enumerate(CLASSES):
            if any(w in t for w in WORDS[c]):
                return _onehot(i)
        return np.full(16, 0.01, dtype=np.float32)

    def classify(self, tokens):
        t = np.asarray(tokens, dtype=np.float64)
        return [(CLASSES[int(r[:len(CLASSES)].argmax())], float(r[:len(CLASSES)].max())) for r in t]
