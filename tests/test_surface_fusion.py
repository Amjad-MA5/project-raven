"""Synthetic checks of the material x height fusion rules (V5); no model weights needed."""
import numpy as np
import pytest

from raven.engine.layers import SIDE_STATES, build_model, classify, road_state_names
from raven.surface_fusion import CODE, GRAVEL, OTHER, PAVED, SOIL, VEG, fuse, implied_material
from tests.test_engine import design, make_cfg

EP, OKD = 10.0, 10.5          # base top = OKD - 0.29 = 10.21


def fused_at(material, z, road=True, occluded=False):
    m = build_model(design(n=2, ep=EP, okd=OKD, road_cols=1), make_cfg())
    col = 0 if road else 1
    Z = np.full((2, 2), np.nan, np.float32); Z[:, col] = z
    geo = classify(Z, m)
    occ = np.zeros((2, 2), bool); occ[:, col] = occluded
    out = fuse(np.full((2, 2), material), geo, Z, m.bands[0].bottom, m.top_tol, occ,
               road_state_names(m), SIDE_STATES)
    return out[0, col]


@pytest.mark.parametrize("material,z,expected", [
    (PAVED, 10.50, "asphalt_finished"),
    (PAVED, 10.47, "asphalt_finished"),              # within the 5 cm finished tolerance (L4)
    (PAVED, 10.35, "asphalt_partial_package"),
    (PAVED, 10.21, "review_paved_at_base_top"),
    (PAVED, 9.80, "review_paved_below_package"),
    (GRAVEL, 10.21, "base_complete"),
    (GRAVEL, 10.35, "review_gravel_above_base_top"),
    (GRAVEL, 10.10, "base_in_progress"),
    (GRAVEL, 10.50, "review_gravel_at_finish"),
    (GRAVEL, 9.50, "earthworks_below_subgrade"),
    (SOIL, 9.50, "earthworks_below_subgrade"),
    (SOIL, 10.00, "subgrade_reached"),
    (SOIL, 10.30, "review_soil_above_subgrade"),
    (VEG, 10.50, "review_vegetation_or_other_on_road"),
    (PAVED, 11.00, "above_design"),
])
def test_road_rules(material, z, expected):
    assert fused_at(material, z) == CODE[expected]


@pytest.mark.parametrize("material,z,expected", [
    (SOIL, 9.50, "side_earthworks_below_subgrade"),
    (SOIL, 10.00, "side_subgrade"),
    (SOIL, 10.30, "side_topsoil_bare"),
    (VEG, 10.30, "side_topsoil_vegetated"),
    (VEG, 10.00, "side_vegetated_below_topsoil"),
    (PAVED, 10.30, "review_paved_outside_road"),
    (GRAVEL, 10.30, "review_gravel_outside_road"),
    (OTHER, 10.30, "side_other"),
    (VEG, 11.00, "above_design"),
])
def test_side_rules(material, z, expected):
    assert fused_at(material, z, road=False) == CODE[expected]


def test_occlusion_and_missing_height_override():
    assert fused_at(PAVED, 10.5, occluded=True) == CODE["occluded"]
    m = build_model(design(n=2, road_cols=1), make_cfg())
    Z = np.full((2, 2), np.nan, np.float32)
    out = fuse(np.zeros((2, 2), int), classify(Z, m), Z, m.bands[0].bottom, m.top_tol, np.zeros((2, 2), bool),
               road_state_names(m), SIDE_STATES)
    assert (out == 0).all()            # classify puts no-height cells outside; nothing is invented


def test_height_veto_turns_paved_base_top_into_gravel():
    mat = np.array([PAVED, PAVED]); fused = np.array([CODE["review_paved_at_base_top"], CODE["asphalt_finished"]])
    assert implied_material(mat, fused).tolist() == [GRAVEL, PAVED]


def test_extra_mask_fills_machine_to_ground():
    """M8: a masked 2 m machine box on flat ground is refilled from the surrounding ground."""
    from raven.config import Config
    from raven.engine.surface import clean_surface
    from raven.grid import Grid
    from pathlib import Path
    cfg = Config({"masks": {"roughness_max": 0.15, "fill_max_distance_m": 5.0, "tall_object_min_height_m": 2.5,
                            "tall_object_max_width_m": 10.0, "mound_max_grade": 0.9}}, Path("."))
    grid = Grid(0.0, 40.0, 0.5, 80, 80, "EPSG:25832")
    z = np.full(grid.shape, 100.0, np.float32)
    box = np.zeros(grid.shape, bool); box[30:42, 34:40] = True      # 6 m x 3 m, 2 m high (below the tall rule)
    z[box] += 2.0
    flight = {"zmean": z, "zmin": z.copy(), "zmax": z.copy()}       # smooth top: roughness alone cannot see it
    plain = clean_surface(flight, grid, cfg)
    masked = clean_surface(flight, grid, cfg, extra_mask=box)
    assert np.nanmax(plain.z[box]) == pytest.approx(102.0)          # baseline keeps the machine as ground
    assert np.allclose(masked.z[box], 100.0) and masked.filled[box].all()
    assert np.allclose(masked.z[~box], plain.z[~box])               # nothing else changes


def test_pavement_gate_moves_unpaved_rise_to_base_and_counts_covered_material():
    """V6: rise into the asphalt band without visible pavement is unbound base; newly paved cells count the
    asphalt present at the end even where gravel already sat in the band at the start."""
    from raven.engine.layers import layer_cake
    from raven.engine.quantities import gate_pavement
    m = build_model(design(n=2, ep=EP, okd=OKD, road_cols=2), make_cfg())   # all road; base top 10.21
    zA = np.full((2, 2), 10.30, np.float32)        # gravel already 9 cm into the asphalt band
    zB = np.full((2, 2), 10.50, np.float32)        # at OKD
    paved_A = np.zeros((2, 2), bool)
    paved_B = np.array([[True, True], [False, False]])
    cake = layer_cake(zA, zB, m)
    assert np.allclose(cake["asphalt"], 0.20, atol=1e-5)                      # geometry only counts the rise
    gated, moved, covered = gate_pavement({k: v.copy() for k, v in cake.items()}, m, zA, zB, paved_A, paved_B)
    assert np.allclose(gated["asphalt"][0], 0.29, atol=1e-5)                  # paved: full package present at B
    assert np.allclose(covered[0], 0.09, atol=1e-5)
    assert np.allclose(gated["asphalt"][1], 0.0) and np.allclose(moved[1], 0.20, atol=1e-5)   # not paved: base
    assert np.allclose(gated["unbound_base"][1], cake["unbound_base"][1] + 0.20, atol=1e-5)


def test_road_area_piece_rules():
    """V7, per 10 m piece: rippled road at OKD - 7 cm is one 'new below design' piece (no striping); a piece at OKD
    is 'new at design'; unchanged road already in the asphalt layer is 'built before'; paved-looking gravel at
    base-top level is review; a piece 'paved' at base-top level at the start (phantom) and paved now is new."""
    from raven.road_area import CLASS, built_at, piece_classes
    code = {v: k for k, v in CLASS.items()}
    rng = np.random.default_rng(0)
    H, W, k = 40, 200, 40                                  # five 10 m pieces at 0.25 m
    okd = np.full((H, W), 10.5); base = okd - 0.29
    road = np.ones((H, W), bool); paved_B = np.ones((H, W), bool); paved_A = np.zeros((H, W), bool)
    zA = base.copy(); zB = okd.copy()
    zB[:, :40] = okd[:, :40] - 0.07 + rng.uniform(-0.03, 0.03, (H, 40))     # piece 0: new, below design, rippled
    zA[:, 80:120] = zB[:, 80:120] = okd[:, 80:120] - 0.01; paved_A[:, 80:120] = True   # piece 2: built before
    zB[:, 120:160] = base[:, 120:160] + 0.01                                 # piece 3: phantom asphalt at base top
    paved_A[:, 160:] = True                                                    # piece 4: 'paved' gravel at base top at A
    zB[:, 160:] = okd[:, 160:] - 0.07                                         # (phantom); 22 cm asphalt laid -> new
    geo = dict(k=k, top_tol=0.03, above_margin=0.10)
    kw = dict(finished_tol=0.05, unchanged_m=0.05, **geo)
    built_A = built_at(road, paved_A, zA, okd, base, **geo)
    cls, by_t, _ = piece_classes(road, built_A, paved_B, zA, zB, okd, base, shortfalls=(0.03, 0.08), **kw)
    want = ["new_below_design", "new_at_design", "built_before", "paved_outside_package", "new_below_design"]
    for p, name in enumerate(want):
        assert (cls[:, 40 * p:40 * (p + 1)] == code[name]).all(), (p, name)
    assert by_t[0.08] - by_t[0.03] == 2 * H * 40           # pieces 0 and 4 (medians -7 cm) join at 8 cm
    # without a start orthophoto, unchanged road inside the asphalt layer is still 'built before'
    cls2, _, _ = piece_classes(road, None, paved_B, zA, zB, okd, base, **kw)
    assert (cls2[:, 80:120] == code["built_before"]).all() and (cls2[:, 40:80] == code["new_at_design"]).all()
    # closure: road built at A that settled 4 cm (or got a surface course) is 'built before', never new twice
    zB2 = zB.copy(); zB2[:, 80:120] -= 0.04
    cls3, _, _ = piece_classes(road, built_A, paved_B, zA, zB2, okd, base, **kw)
    assert (cls3[:, 80:120] == code["built_before"]).all()



def test_road_area_markings():
    """V8: a marked new piece is finished whatever its height in the layer, and gives the as-built asphalt
    thickness when it started at the base top; a marked piece outside the layer is an existing road."""
    from raven.road_area import CLASS, built_at, piece_classes
    code = {v: k for k, v in CLASS.items()}
    H, W, k = 40, 120, 40
    okd = np.full((H, W), 10.5); base = okd - 0.29
    road = np.ones((H, W), bool); paved = np.ones((H, W), bool)
    zA = base.copy(); zB = okd - 0.07                       # all pieces: gravel at base top -> 22 cm asphalt
    zB[:, 80:] = okd[:, 80:] + 0.40                          # piece 2: marked but 40 cm above design: existing road
    marked = np.zeros((H, W)); marked[:, :40] = 3.0; marked[:, 80:] = 3.0
    geo = dict(k=k, top_tol=0.03, above_margin=0.10)
    built_A = built_at(road, np.zeros((H, W), bool), zA, okd, base, **geo)
    kw = dict(finished_tol=0.05, unchanged_m=0.05, shortfalls=(0.03,), marked_B=marked, **geo)
    cls, by_t, thick = piece_classes(road, built_A, paved, zA, zB, okd, base, marking_ring=0, **kw)
    assert (cls[:, :40] == code["new_marked"]).all()                     # 7 cm low but marked: finished
    assert (cls[:, 40:80] == code["new_below_design"]).all()             # same height, unmarked: partial package
    assert (cls[:, 80:] == code["existing_road_other_level"]).all()
    assert by_t[0.03] == H * 40                                          # only the marked piece is finished at 3 cm
    assert thick == [(H * 40, pytest.approx(0.22))]
    # section rule: with one ring of neighbours the unmarked middle piece belongs to a marked road section
    cls_ring, _, _ = piece_classes(road, built_A, paved, zA, zB, okd, base, marking_ring=1, **kw)
    assert (cls_ring[:, 40:80] == code["new_marked"]).all()


def test_finalize_finished_reconciles_with_raster():
    """Final decision: the billed finished-road line equals the 0.5 m raster sum (backend/workbook reconcile),
    and the height-only value survives as a non-billable cross-check line."""
    from raven.grid import Grid
    from raven.road_area import finalize_finished
    grid = Grid(0.0, 10.0, 0.5, 4, 4, "EPSG:25832")
    cls = np.zeros((8, 8), np.uint8); cls[:4, :4] = 5; cls[0:2, 4:6] = 1; cls[6, 6] = 1     # last: 1 of 4 sub-cells
    old = np.zeros((4, 4), np.uint8); old[3, 3] = 255
    items = [dict(item="Road area finished to design surface", unit="m2", value=9.0, uncertainty=None,
                  range=[8.0, 10.0], billable=True, assumptions=["A3"], note="")]
    extra = dict(rasters={"newly_finished_road": old}, info={"finished_sensitivity": []})
    ra = dict(raster=cls, sens={"3cm": 4, "5cm": 5, "8cm": 6}, finished_codes=(1, 5))
    finalize_finished(items, extra, ra, grid, 0.05)
    new = extra["rasters"]["newly_finished_road"]
    assert (new == 1).sum() == 5 and new[3, 3] == 255              # 4 cells from the marked block + 1 full cell
    assert items[0]["value"] == pytest.approx(5 * 0.25, abs=0.06) and items[0]["billable"] and "V8" in items[0]["assumptions"]
    assert items[1]["value"] == 9.0 and not items[1]["billable"] and "cross-check" in items[1]["item"]
