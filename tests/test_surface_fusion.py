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


def test_road_area_decides_per_piece_not_per_cell():
    """V7: a road sitting at OKD - 7 cm with +-3 cm ripple is 'below design' as a whole piece (no striping);
    a piece at OKD is 'at design'; paved far below the package is a review cell; built before stays apart."""
    from raven.road_area import CLASS, area_classes
    code = {v: k for k, v in CLASS.items()}
    rng = np.random.default_rng(0)
    H, W, k = 40, 80, 40                                     # 10 m x 20 m at 0.25 m: two 10 m pieces
    road = np.ones((H, W), bool)
    dokd = np.where(np.arange(W) < 40, -0.07, 0.0)[None, :] + rng.uniform(-0.03, 0.03, (H, W))
    built_B = np.ones((H, W), bool); built_A = np.zeros((H, W), bool)
    built_A[:4, 60:] = True                                  # an old paved patch already at design level
    outside = np.zeros((H, W), bool)
    built_B[-2:, :2] = False; outside[-2:, :2] = True        # paved but far below the package
    new = built_B & ~built_A
    cls, med = area_classes(road, built_A, built_B, new, outside, dokd, k, tol=0.05)
    left, right = cls[:, :40], cls[:, 40:]
    assert set(np.unique(left)) == {code["new_below_design"], code["paved_outside_package"]}
    assert (right[4:] == code["new_at_design"]).all() and (right[:4, 20:] == code["built_before"]).all()
    assert (dokd[:, :40] >= -0.05).any()                     # a per-cell rule would have striped this piece
