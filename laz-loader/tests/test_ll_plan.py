"""Planner: the pure splitting function and the plan built from a real (synthetic) file."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import quiet
from synth import make_laz
from laz_loader.plan import PlanError, load_plan, make_plan, split_bins, write_plan


def band_counts(counts, bands):
    return [int(counts[lo:hi].sum()) for lo, hi in bands]


def check_partition(counts, bands):
    """Bands are half-open bin ranges, ordered from the top, touching, covering exactly the non-empty span, each holding a point."""
    nz = np.flatnonzero(counts)
    assert bands[0][1] == nz[-1] + 1 and bands[-1][0] == nz[0]
    for (lo, hi), (lo2, hi2) in zip(bands, bands[1:]):
        assert lo == hi2, "bands must touch without gap or overlap"
    assert all(hi > lo and counts[lo:hi].sum() > 0 for lo, hi in bands)
    assert sum(band_counts(counts, bands)) == counts.sum()


@pytest.mark.parametrize("seed", range(300))
def test_max_points_properties_on_random_histograms(seed):
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 40, rng.integers(1, 60))
    counts = np.where(rng.random(len(counts)) < 0.25, 0, counts).astype(np.int64)       # a quarter of the bins are empty
    if counts.sum() == 0:
        counts[rng.integers(0, len(counts))] = 5
    m = int(rng.integers(1, 120))
    bands = split_bins(counts, "max-points", max_points=m)
    check_partition(counts, bands)
    sizes = band_counts(counts, bands)
    for (lo, hi), n in zip(bands, sizes):
        assert n <= m or np.count_nonzero(counts[lo:hi]) == 1, "a band may exceed the budget only when it holds one non-empty bin"
    # greedy and top-first: taking one more bin from below would have broken the budget
    for (lo, _), n in zip(bands[:-1], sizes[:-1]):
        assert n + counts[lo - 1] > m


def test_single_bin_over_budget_is_kept_whole_and_flagged(tmp_path):
    src = make_laz(tmp_path / "s.laz", n=3000, y_segments=((0, 500, 1.0),))        # all points inside one 1 m bin (bin = 1000 ints)
    plan = make_plan(src, max_points=1000, log=quiet)
    assert len(plan["pieces"]) == 1 and plan["pieces"][0]["over_budget"] is True and plan["pieces"][0]["points"] == 3000


def test_bands_mode_gives_requested_count_when_possible():
    counts = np.full(40, 10, dtype=np.int64)
    bands = split_bins(counts, "bands", bands=4)
    check_partition(counts, bands)
    assert len(bands) == 4 and band_counts(counts, bands) == [100, 100, 100, 100]
    assert len(split_bins(np.array([0, 5, 0]), "bands", bands=6)) == 1             # fewer bins than bands: never an empty band


def test_height_mode_skips_empty_bands_and_starts_at_the_top():
    counts = np.array([3, 0, 0, 0, 0, 0, 0, 0, 4, 2], dtype=np.int64)
    bands = split_bins(counts, "height", bins_per_band=2)
    assert bands[0] == (8, 10) and bands[-1] == (0, 2) and len(bands) == 2          # the empty stretch between them makes no band


@pytest.mark.parametrize("kwargs", [dict(mode="max-points", max_points=0), dict(mode="bands", bands=0), dict(mode="height", bins_per_band=0), dict(mode="nope")])
def test_bad_parameters_raise(kwargs):
    with pytest.raises(PlanError):
        split_bins(np.array([1, 2, 3]), **kwargs)


def test_no_points_raises():
    with pytest.raises(PlanError):
        split_bins(np.zeros(5, dtype=np.int64), "max-points", max_points=10)


def test_plan_from_file_is_exact_and_top_first(source):
    plan = make_plan(source, max_points=15_000, log=quiet)
    ps = plan["pieces"]
    assert sum(p["points"] for p in ps) == plan["source"]["points"] == 60_000
    assert len(ps) >= 4 and [p["id"] for p in ps] == [f"p{k:02d}" for k in range(1, len(ps) + 1)]
    assert all(a["lo_int"] == b["hi_int"] for a, b in zip(ps, ps[1:])), "pieces must touch"
    assert ps[0]["hi_m"] > ps[-1]["hi_m"], "p01 is the top"
    assert plan["split"]["axis"] == "y" and plan["split"]["order"] == "top-first"
    assert len(plan["source"]["sha256"]) == 64 and plan["source"]["crs"] == "EPSG:25832"


def test_plan_hash_depends_on_split_not_on_time(source):
    a, b = make_plan(source, max_points=15_000, log=quiet), make_plan(source, max_points=15_000, log=quiet)
    c = make_plan(source, max_points=20_000, log=quiet)
    assert a["plan_hash"] == b["plan_hash"] != c["plan_hash"]


def test_height_and_band_modes_from_file(source):
    h = make_plan(source, height_m=20.0, log=quiet)                                   # 20 m = 20 000 ints
    assert [p["hi_int"] - p["lo_int"] for p in h["pieces"]] == [20_000, 20_000, 20_000]
    b = make_plan(source, bands=3, log=quiet)
    assert len(b["pieces"]) == 3 and sum(p["points"] for p in b["pieces"]) == 60_000


def test_options_are_exclusive_and_validated(source):
    with pytest.raises(PlanError):
        make_plan(source, max_points=10, bands=2, log=quiet)
    with pytest.raises(PlanError):
        make_plan(source, axis="z", log=quiet)
    with pytest.raises(PlanError):
        make_plan(source, bin_m=0, log=quiet)


def test_axis_x_and_auto(source):
    assert make_plan(source, axis="x", max_points=15_000, log=quiet)["split"]["axis"] == "x"
    assert make_plan(source, axis="auto", max_points=15_000, log=quiet)["split"]["axis"] == "y"      # Y spans 60 m, X only 3 m


def test_write_and_load_round_trip(source, tmp_path):
    plan = make_plan(source, max_points=15_000, log=quiet)
    write_plan(plan, tmp_path / "r")
    assert load_plan(tmp_path / "r") == plan
