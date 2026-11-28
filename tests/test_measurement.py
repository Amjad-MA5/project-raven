"""Regression checks for P1 footprint uncertainty, clearance and finished-road scenarios."""
from dataclasses import replace

import numpy as np
import pytest

from raven.config import load_config
from raven.engine.align import vertical_bias
from raven.engine.layers import build_model, classify
from raven.engine.quantities import _completed_areas, finished_sensitivity, interval, volume_uncertainty
from raven.engine.surface import clean_surface
from raven.grid import Grid


def grid(n, res=1.0):
    return Grid(0., n * res, res, n, n, "EPSG:25832")


def surface(z, g, cfg):
    return clean_surface({"zmean": z, "zmin": z, "zmax": z}, g, cfg)


def test_uncertainty_tracks_occupied_blocks_and_partial_edges():
    g = grid(5)
    u = dict(block_size_m=2, block_sigma_m=0.04, common_sigma_m=0.01)
    mask = np.zeros(g.shape, bool)
    assert volume_uncertainty(mask, g, u) == 0
    mask[:2, :2] = True
    assert volume_uncertainty(mask, g, u) == pytest.approx(np.hypot(.04*4, .01*4))
    mask[:] = False
    mask[::4, ::4] = True
    assert volume_uncertainty(mask, g, u) == pytest.approx(np.hypot(.04*2, .01*4))


def test_calibration_uses_block_means_and_marks_sparse_controls():
    cfg = load_config()
    cfg["uncertainty"]["block_size_m"] = 2
    g = grid(4)
    a = surface(np.zeros(g.shape, np.float32), g, cfg)
    vals = np.repeat(np.repeat([[0., .01], [.02, .03]], 2, axis=0), 2, axis=1).astype("float32")
    b = surface(vals, g, cfg)
    all_cells = np.ones(g.shape, bool)
    params = vertical_bias(a, b, all_cells, g, cfg)["volume_uncertainty"]
    assert not params["block_fallback"]
    assert params["block_sigma_m"] == pytest.approx(.014826)
    assert params["common_sigma_m"] == cfg["alignment"]["residual_sigma_m"]
    params = vertical_bias(a, b, ~all_cells, g, cfg)["volume_uncertainty"]
    assert params["block_fallback"] and params["n_reference_blocks"] == 0


def test_finish_scenarios_match_classification_with_bridges_gaps_and_above_design():
    cfg = load_config()
    g = grid(5)
    a = np.full(g.shape, 9.8, np.float32)
    b = np.full(g.shape, 9.94, np.float32)
    a[0] = 9.96
    a[1] = 10.4
    b[2] = 10.3
    a[3,0] = np.nan
    bridge = np.zeros_like(a, bool)
    bridge[4,0] = True
    model = build_model({"subgrade": np.full_like(a, 9.5), "finished": np.full_like(a, 10.)}, cfg)
    scenarios = finished_sensitivity(a, b, model, bridge, g, [.03,.08])
    for scenario in scenarios:
        m = replace(model, finished_tol=scenario["shortfall_m"])
        states = [classify(np.where(~bridge, z, np.nan), m) for z in (a, b)]
        assert scenario["newly_finished_m2"] == _completed_areas(*states, m, g.cell_area)["finished"]
    assert len(scenarios) == 3


def test_smooth_stockpile_preserved_and_vertical_equipment_removed():
    cfg = load_config()
    g = grid(81, .5)
    y,x = np.indices(g.shape)
    mound = np.maximum(4.2 - .7 * np.hypot(x-40,y-40) * g.res, 0).astype("float32")
    s = surface(mound, g, cfg)
    assert np.allclose(s.z, mound)
    truck = np.zeros_like(mound)
    truck[37:43,30:50] = 3.5
    s = surface(truck, g, cfg)
    assert np.all(s.tall[37:43,30:50])
    assert np.max(s.z) == 0


def test_cut_holdout_reconciles_and_counts_overlap_once():
    cfg = load_config()
    g = grid(31)
    a = np.full(g.shape, 11., np.float32)
    b = np.full(g.shape, 9., np.float32)
    a[15:17,15:17] = 15.  # object disappears over excavated ground
    model = build_model(dict(subgrade=np.full_like(a,10.), finished=np.full_like(a,10.5)), cfg)
    u = dict(block_size_m=50., block_sigma_m=.04, common_sigma_m=.01)
    lines, extra = interval(surface(a,g,cfg), surface(b,g,cfg), dict(bias_m=0., volume_uncertainty=u),
                            model, np.zeros(g.shape,bool), g, cfg)
    by_name = {line["item"]: line for line in lines}
    cut = by_name["Earthworks cut – total"]
    withheld = by_name["Lowering beneath disappeared tall objects"]
    assert not withheld["billable"] and withheld["value"] == 8
    assert by_name["Disappeared tall-object footprint"]["value"] == 4
    assert cut["value"] + withheld["value"] == 2 * a.size
    assert float(extra["rasters"]["cut_billable_depth"].sum()) == cut["value"]
    assert cut["uncertainty"] == pytest.approx((a.size - 4) * np.hypot(.04,.01), abs=.05)


def test_spatial_evidence_respects_signed_fill_nodata_and_square_boundaries(tmp_path):
    from raven.evidence import survey_squares

    g = Grid(500099, 4500001, 1., 2, 2, "EPSG:25832")
    interval_name = "2025-01-01->2026-01-01"
    suffix = "_2025-01-01_2026-01-01.tif"
    rasters = tmp_path / "rasters"
    for name in ("change_earthworks", "cut_billable_depth", "change_topsoil", "cut_pending_review"):
        g.write(rasters / (name + suffix), np.array([[np.nan, -3.], [2., 3.]], np.float32))
    g.write(rasters / ("newly_finished_road" + suffix), np.array([[255, 1], [0, 1]], np.uint8), nodata=255)
    report = dict(intervals={interval_name: {}}, design={"layers": []}, grid={"crs": g.crs})
    fields, rows = survey_squares(report, tmp_path)
    sums = {(r[1], r[2]): dict(zip(fields, r[3:])) for r in rows}
    assert len(sums) == 3
    assert sum(r["fill_m3"] for r in sums.values()) == 5.
    assert sum(r["finished_m2"] for r in sums.values()) == 2.
    assert sums[(500100, 4500000)]["fill_m3"] == 0.
    assert sums[(500000, 4499900)]["fill_m3"] == 2.


def test_empty_reference_blocks_can_be_serialized_in_validation_json():
    import json
    from raven.validate import block_sigma

    g = grid(3)
    data = block_sigma(np.zeros(g.shape), np.zeros(g.shape, bool), g, scales=[2])
    assert data[0]["blocks"] == 0 and data[0]["nmad_cm"] is None
    json.dumps(data, allow_nan=False)


def test_project_earthworks_count_only_consecutive_phases():
    from raven.engine.quantities import earthwork_activity

    def phase(fill, below, above):
        values = {"Earthworks fill (below design subgrade)": fill, "Earthworks cut – total": below + above,
                  "  of which cut below design subgrade": below,
                  "  of which excavation above subgrade (soil / old pavement)": above,
                  "Lowering beneath disappeared tall objects": 99, "Asphalt placed": 100}
        return {"items": [{"item": k, "value": v} for k, v in values.items()]}

    a, b, c = "2024-01-01", "2024-06-01", "2024-12-01"
    report = {"flights": {c: {}, a: {}, b: {}},
              "intervals": {f"{a}->{b}": phase(10, 3, 1), f"{b}->{c}": phase(20, 0, 2),
                            f"{a}->{c}": phase(30, 3, 3)}}
    result = earthwork_activity(report)
    assert [(p["start"], p["end"]) for p in result["phases"]] == [(a,b), (b,c)]
    assert result["totals"] == {"fill_m3": 30, "cut_m3": 6, "cut_below_subgrade_m3": 3,
                                "cut_above_subgrade_m3": 3, "gross_activity_m3": 36}
