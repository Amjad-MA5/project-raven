"""Synthetic checks of the layer-cake engine: known geometry in, exact quantities out."""
from pathlib import Path

import numpy as np
import pytest

from raven.config import Config
from raven.engine.layers import build_model, classify, layer_cake, road_state_names
from raven.engine.quantities import _completed_areas


def make_cfg(asphalt=0.29):
    raw = {"layers": {"stack": [{"name": "asphalt", "thickness": asphalt, "density_t_m3": 2.45},
                                {"name": "unbound_base", "thickness": "rest"}],
                      "finished_tolerance": 0.05, "layer_top_tolerance": 0.03, "above_design_margin": 0.10},
           "sides": {"topsoil_thickness": 0.30}}
    return Config(raw, Path("."))


def design(n=10, ep=10.0, okd=10.5, road_cols=6):
    E = np.full((n, n), ep, np.float32)
    O = np.full((n, n), np.nan, np.float32)
    O[:, :road_cols] = okd           # left 6 columns = paved road, rest = sides
    return {"subgrade": E, "finished": O}


def test_full_build_from_below_subgrade():
    m = build_model(design(), make_cfg())
    zA = np.full((10, 10), 9.0, np.float32)            # 1 m below subgrade everywhere
    zB = np.where(m.road, 10.5, 10.3).astype(np.float32)  # road finished, sides topsoiled
    c = layer_cake(zA, zB, m)
    assert np.nansum(c["earthworks"]) == pytest.approx(100 * 1.0)          # 1 m everywhere
    assert np.nansum(c["asphalt"]) == pytest.approx(60 * 0.29, rel=1e-5)
    assert np.nansum(c["unbound_base"]) == pytest.approx(60 * 0.21, rel=1e-5)
    assert np.nansum(c["topsoil"]) == pytest.approx(40 * 0.30, rel=1e-5)
    assert np.nansum(c["above_design"]) == pytest.approx(0)


def test_cut_and_above_design():
    m = build_model(design(), make_cfg())
    zA = np.full((10, 10), 12.0, np.float32)           # 1.5 m above finished road (preload)
    zB = np.full((10, 10), 10.0, np.float32)           # cut down to subgrade
    c = layer_cake(zA, zB, m)
    assert np.nansum(c["earthworks"]) == pytest.approx(0)                  # never below EP
    assert np.nansum(c["asphalt"]) == pytest.approx(0)                     # removal is never "layer placed"
    assert np.nansum(c["above_design"]) == pytest.approx(0)
    # all removal above EP is excavation: road 2.0 m (12 -> 10), sides 2.0 m
    assert np.nansum(c["excavation_above_subgrade"]) == pytest.approx(100 * 2.0, rel=1e-5)


def test_above_design_split_original_vs_added():
    from raven.engine.quantities import above_design_split
    m = build_model(design(), make_cfg())
    base = np.full((10, 10), 11.0, np.float32)          # original ground 0.5 m above OKD on the road
    z = base.copy(); z[:, :3] = 13.0                    # a 2 m stockpile on 3 road columns
    orig, added = above_design_split(z, base, m)
    assert np.nansum(orig[m.road]) == pytest.approx(60 * 0.5, rel=1e-5)
    assert np.nansum(added[m.road]) == pytest.approx(30 * 2.0, rel=1e-5)


def test_thin_structure_clips_fixed_layer():
    d = design(okd=10.2)                                  # only 20 cm structure < 29 cm asphalt
    m = build_model(d, make_cfg())
    a, base = m.bands
    assert np.allclose((a.top - a.bottom)[m.road], 0.2)
    assert np.allclose((base.top - base.bottom)[m.road], 0.0)


def test_states_and_completed_areas():
    m = build_model(design(), make_cfg())
    names = road_state_names(m)
    assert names == ["below_subgrade", "subgrade_reached", "unbound_base_complete", "finished", "above_design"]
    zA = np.where(m.road, 10.21, 10.0).astype(np.float32)   # base top reached on road; sides at subgrade
    zB = np.where(m.road, 10.49, 10.3).astype(np.float32)   # finished (within tolerance); sides topsoiled
    stA, stB = classify(zA, m), classify(zB, m)
    assert (stA[m.road] == names.index("unbound_base_complete")).all()
    assert (stB[m.road] == names.index("finished")).all()
    a = _completed_areas(stA, stB, m, 1.0)
    assert a["finished"] == 60 and a["unbound_base_complete"] == 0 and a["subgrade_reached"] == 0
    assert a["side_topsoil"] == 40


def test_injected_volume_is_recovered():
    """P4 seed: a 100 m³ heap added to an otherwise unchanged surface must come back as 100 m³."""
    m = build_model(design(n=40, road_cols=40), make_cfg())
    zA = np.full((40, 40), 9.0, np.float32)
    zB = zA.copy(); zB[10:20, 10:20] += 1.0              # 100 cells × 1 m × 1 m² = 100 m³ below EP
    c = layer_cake(zA, zB, m)
    assert np.nansum(c["earthworks"]) == pytest.approx(100.0)
