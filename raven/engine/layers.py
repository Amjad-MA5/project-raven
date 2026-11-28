"""Layer model ("layer cake") between design subgrade EP and finished surface OKD.

Road footprint (EP and OKD both defined): layers stacked top-down from OKD with configured thicknesses;
the layer with thickness "rest" fills down to EP. Where the structure is thinner than the fixed layers
(road edges), fixed layers are clipped from the bottom (L2).
Sides (EP only: slopes, shoulders, ditches): earthworks below EP, topsoil band EP .. EP+topsoil.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# state codes (uint8 rasters); 255 = outside design / no data
OUTSIDE = 255


@dataclass
class Band:
    name: str
    bottom: np.ndarray
    top: np.ndarray
    density: float | None = None


@dataclass
class LayerModel:
    ep: np.ndarray
    okd: np.ndarray
    road: np.ndarray          # bool: paved design footprint
    sides: np.ndarray         # bool: design area outside the paved footprint
    bands: list               # road layers, top-down (asphalt first)
    topsoil_top: np.ndarray   # sides: EP + topsoil thickness
    finished_tol: float
    top_tol: float
    above_margin: float

    @property
    def work_area(self) -> np.ndarray:
        return self.road | self.sides

    def finished_top(self) -> np.ndarray:
        """design finished surface everywhere in the work area"""
        return np.where(self.road, self.okd, self.topsoil_top)


def build_model(design: dict, cfg) -> LayerModel:
    ep, okd = design["subgrade"], design["finished"]
    road = np.isfinite(ep) & np.isfinite(okd)
    sides = np.isfinite(ep) & ~np.isfinite(okd)
    L = cfg["layers"]
    stack = L["stack"]
    if sum(1 for l in stack if l["thickness"] == "rest") != 1 or stack[-1]["thickness"] != "rest":
        raise ValueError("layers.stack needs exactly one 'rest' layer, at the bottom")
    total = np.where(road, np.clip(okd - ep, 0, None), 0).astype(np.float32)
    bands, top, remaining = [], np.where(road, okd, np.nan).astype(np.float32), total.copy()
    for l in stack[:-1]:
        t = np.minimum(float(l["thickness"]), remaining)   # clip fixed layers where the structure is thin
        bands.append(Band(l["name"], top - t, top.copy(), l.get("density_t_m3")))
        top = top - t; remaining = remaining - t
    bands.append(Band(stack[-1]["name"], np.where(road, ep, np.nan).astype(np.float32), top.copy(),
                      stack[-1].get("density_t_m3")))
    topsoil = (ep + float(cfg["sides"]["topsoil_thickness"])).astype(np.float32)
    return LayerModel(ep, okd, road, sides, bands, topsoil, float(L["finished_tolerance"]),
                      float(L["layer_top_tolerance"]), float(L["above_design_margin"]))


def road_state_names(model: LayerModel) -> list[str]:
    """0 below subgrade, 1 subgrade reached, 2.. each layer completed bottom-up, last+1 above design"""
    names = ["below_subgrade", "subgrade_reached"]
    for b in reversed(model.bands[1:]):  # bottom-up, excluding the top layer (= finished)
        names.append(f"{b.name}_complete")
    names += ["finished", "above_design"]
    return names


SIDE_STATES = ["side_below_subgrade", "side_at_subgrade", "side_topsoil", "side_above_design"]


def classify(z: np.ndarray, model: LayerModel) -> np.ndarray:
    """Per-cell build state. Road codes 0..N (road_state_names), side codes 100+k (SIDE_STATES),
    OUTSIDE where no design or no data."""
    top_tol, above_margin = model.top_tol, model.above_margin
    st = np.full(z.shape, OUTSIDE, np.uint8)
    ok = np.isfinite(z)
    r = model.road & ok
    names = road_state_names(model)
    code = np.zeros(z.shape, np.uint8)
    code[r & (z >= model.ep - top_tol)] = 1
    for k, b in enumerate(reversed(model.bands[1:])):   # tops of lower layers, bottom-up
        code[r & (z >= b.top - top_tol)] = 2 + k
    code[r & (z >= model.okd - model.finished_tol)] = len(names) - 2
    code[r & (z > model.okd + above_margin)] = len(names) - 1
    st[r] = code[r]
    s = model.sides & ok
    sc = np.zeros(z.shape, np.uint8)
    sc[s & (z >= model.ep - top_tol)] = 1
    sc[s & (z >= model.ep + top_tol + 0.05)] = 2
    sc[s & (z > model.topsoil_top + above_margin)] = 3
    st[s] = 100 + sc[s]
    return st


def band_change(zA: np.ndarray, zB: np.ndarray, bottom, top) -> np.ndarray:
    """Signed thickness of material added (+) / removed (−) inside [bottom, top] between A and B."""
    lo, hi = np.fmin(zA, zB), np.fmax(zA, zB)
    sgn = np.sign(zB - zA)
    return sgn * np.clip(np.fmin(hi, top) - np.fmax(lo, bottom), 0, None)


def layer_cake(zA: np.ndarray, zB: np.ndarray, model: LayerModel) -> dict:
    """Per-cell thickness change [m] per component (nan outside the work area / no data).

    Placement (surface goes up) is split into: fill below EP, each road layer band, topsoil band (sides),
    and material above the design surface (not billable). Removal (surface goes down) is ALWAYS excavation,
    whatever band it passes through (soil, old pavement, cut down from above design):
      earthworks  = signed change below EP (+ fill / − cut)
      excavation_above_subgrade = removal above EP (≥ 0, billable cut / break-up)
    """
    ok = model.work_area & np.isfinite(zA) & np.isfinite(zB)
    nan = np.full(zA.shape, np.nan, np.float32)
    up = np.where(zB > zA, 1.0, 0.0)
    out = {}
    out["earthworks"] = np.where(ok, np.fmin(zB, model.ep) - np.fmin(zA, model.ep), nan)
    for b in model.bands:
        out[b.name] = np.where(ok & model.road, up * band_change(zA, zB, b.bottom, b.top), nan)
    out["topsoil"] = np.where(ok & model.sides, up * band_change(zA, zB, model.ep, model.topsoil_top), nan)
    top = model.finished_top()
    out["above_design"] = np.where(ok, up * band_change(zA, zB, top, np.full_like(top, 1e4)), nan)
    removed_above_ep = np.clip(np.fmax(zA, model.ep) - np.fmax(zB, model.ep), 0, None)
    out["excavation_above_subgrade"] = np.where(ok, removed_above_ep, nan)
    return out
