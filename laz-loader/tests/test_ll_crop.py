"""Crop: exactness of the pieces, header metadata, resume/skip, and failure handling."""
from __future__ import annotations

import json
import os
import shutil

import laspy
import numpy as np
import pytest

from conftest import quiet
from synth import make_laz
from laz_loader.crop import CropError, crop, load_manifest, parse_pieces
from laz_loader.plan import load_plan, make_plan, write_plan


def raw(path):
    return laspy.read(str(path)).points.array


def pieces_of(run):
    return load_manifest(run)["pieces"]


def test_pieces_hold_exactly_the_source_records(run_dir, source):
    """Every field of every point, byte for byte: the pieces, concatenated, are the source, in another order."""
    src = raw(source)
    got = np.concatenate([raw(run_dir / e["file"]) for e in pieces_of(run_dir)])
    assert got.dtype == src.dtype and len(got) == len(src)
    key = lambda a: np.lexsort((a["X"], a["Y"], a["Z"], a["gps_time"]))
    assert np.array_equal(got[key(got)], src[key(src)])


@pytest.fixture()
def edge_run(tmp_path, source):
    """A source with five points on every 1 m bin boundary, so every band edge, whichever the planner picks, has points exactly on it."""
    las = laspy.read(str(source))
    y = np.array(las.Y)
    y[:300] = np.repeat(np.arange(60) * 1000, 5)
    las.Y = y
    src = tmp_path / "edges.laz"
    las.write(str(src))
    out = tmp_path / "edge-run"
    write_plan(make_plan(src, max_points=12_000, log=quiet), out)
    crop(src, out, "all", log=quiet)
    return src, out


def test_points_stay_inside_their_band_and_edges_go_to_the_upper_piece(edge_run):
    src, out = edge_run
    plan, s = load_plan(out), raw(src)
    assert len(plan["pieces"]) >= 4
    for p in plan["pieces"]:
        y = raw(out / "pieces" / f"{p['id']}.laz")["Y"].astype(np.int64)
        assert y.min() >= p["lo_int"] and y.max() < p["hi_int"]
    for upper, lower in zip(plan["pieces"], plan["pieces"][1:]):
        edge = upper["lo_int"]
        assert edge == lower["hi_int"]
        on_edge = int((s["Y"] == edge).sum())
        assert on_edge >= 5
        yu = raw(out / "pieces" / f"{upper['id']}.laz")["Y"]
        yl = raw(out / "pieces" / f"{lower['id']}.laz")["Y"]
        assert int((yu == edge).sum()) == on_edge and int((yl == edge).sum()) == 0        # band is [lo, hi): the edge belongs to the upper piece


def test_header_metadata_is_carried_over(run_dir, source):
    with laspy.open(str(source)) as f:
        sh = f.header
    for e in pieces_of(run_dir):
        with laspy.open(str(run_dir / e["file"])) as f:
            h = f.header
            assert (str(h.version), h.point_format.id) == (str(sh.version), sh.point_format.id)
            assert np.array_equal(h.scales, sh.scales) and np.array_equal(h.offsets, sh.offsets)
            assert h.parse_crs().to_epsg() == 25832
            assert h.point_count == e["points"]
        las = laspy.read(str(run_dir / e["file"]))
        assert np.all(las.header.mins <= las.xyz.min(axis=0) + 1e-9) and np.all(las.header.maxs >= las.xyz.max(axis=0) - 1e-9), "header box must contain every point"


def test_manifest_matches_files_and_plan(run_dir):
    plan, man = load_plan(run_dir), load_manifest(run_dir)
    assert man["plan_hash"] == plan["plan_hash"]
    assert [e["id"] for e in man["pieces"]] == [p["id"] for p in plan["pieces"]]
    for e, p in zip(man["pieces"], plan["pieces"]):
        assert e["points"] == p["points"] and (run_dir / e["file"]).stat().st_size == e["bytes"]
    assert not list((run_dir / "pieces").glob("*.part"))


def test_second_run_skips_everything_and_keeps_files(run_dir, source):
    before = {f.name: f.stat().st_mtime_ns for f in (run_dir / "pieces").glob("*.laz")}
    msgs = []
    crop(source, run_dir, "all", log=msgs.append)
    assert any("nothing to do" in m for m in msgs)
    assert before == {f.name: f.stat().st_mtime_ns for f in (run_dir / "pieces").glob("*.laz")}


def test_cropping_in_two_steps_equals_one_step(tmp_path, source, run_dir):
    out = tmp_path / "two"
    write_plan(load_plan(run_dir), out)
    crop(source, out, "1", log=quiet)
    assert [e["id"] for e in pieces_of(out)] == ["p01"]
    first = (out / "pieces" / "p01.laz").stat().st_mtime_ns
    crop(source, out, "all", log=quiet)
    assert (out / "pieces" / "p01.laz").stat().st_mtime_ns == first, "p01 was already written for this plan and must not be rewritten"
    assert [e["sha256"] for e in pieces_of(out)] == [e["sha256"] for e in pieces_of(run_dir)], "same plan, same bytes"


def test_force_rewrites(run_dir, source):
    f = run_dir / "pieces" / "p01.laz"
    old = f.stat().st_mtime_ns
    crop(source, run_dir, "1", force=True, log=quiet)
    assert f.stat().st_mtime_ns > old


def test_pieces_of_another_plan_are_not_mixed_in(run_dir, source):
    write_plan(make_plan(source, max_points=30_000, log=quiet), run_dir)                # a different plan lands in the same directory
    with pytest.raises(CropError, match="different plan"):
        crop(source, run_dir, "all", log=quiet)
    crop(source, run_dir, "all", force=True, log=quiet)
    assert len(pieces_of(run_dir)) == len(load_plan(run_dir)["pieces"])


def test_changed_source_is_refused(tmp_path, source, run_dir):
    other = tmp_path / "other.laz"
    shutil.copy(source, other)
    with open(other, "r+b") as fh:                                                       # flip one byte in the middle of the payload
        fh.seek(other.stat().st_size // 2)
        b = fh.read(1)
        fh.seek(-1, os.SEEK_CUR)
        fh.write(bytes([b[0] ^ 0xFF]))
    out = tmp_path / "o2"
    write_plan(load_plan(run_dir), out)
    with pytest.raises(CropError, match="differs"):
        crop(other, out, "all", log=quiet)
    assert not (out / "pieces").exists() or not any((out / "pieces").iterdir())


def test_plan_that_miscounts_leaves_no_files(tmp_path, source, run_dir):
    plan = load_plan(run_dir)
    plan["pieces"][1]["points"] += 1                                                      # tamper without touching the hash
    out = tmp_path / "bad"
    out.mkdir()
    (out / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(CropError, match="plan counted"):
        crop(source, out, "all", log=quiet)
    assert list((out / "pieces").iterdir()) == [] and not (out / "manifest.json").exists()


def test_plan_that_does_not_cover_the_file_leaves_no_files(tmp_path, source, run_dir):
    plan = load_plan(run_dir)
    plan["pieces"][0]["lo_int"] += 5_000                                                  # opens a gap: points of the first band fall outside every band
    out = tmp_path / "gap"
    out.mkdir()
    (out / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(CropError, match="outside every planned band"):
        crop(source, out, "all", log=quiet)
    assert list((out / "pieces").iterdir()) == []


def test_point_exactly_on_the_top_edge_is_outside_the_plan(tmp_path, source, run_dir):
    """Bands are half-open: a plan whose top edge sits on an existing point's value does not cover that point."""
    plan = load_plan(run_dir)
    plan["pieces"][0]["hi_int"] = int(raw(source)["Y"].max())
    out = tmp_path / "top"
    out.mkdir()
    (out / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(CropError, match="outside every planned band"):
        crop(source, out, "all", log=quiet)
    assert list((out / "pieces").iterdir()) == []


def test_missing_source_and_missing_plan(tmp_path, run_dir):
    with pytest.raises(CropError, match="no such file"):
        crop(tmp_path / "nope.laz", run_dir, "all", log=quiet)
    with pytest.raises(Exception):
        crop(tmp_path / "x.laz", tmp_path / "empty-run", "all", log=quiet)


def test_x_axis_bands(tmp_path):
    src = make_laz(tmp_path / "w.laz", n=20_000, seed=3, x_range=(0, 40_000), y_segments=((0, 1000, 1.0),))
    out = tmp_path / "xrun"
    plan = make_plan(src, axis="x", max_points=6_000, log=quiet)
    write_plan(plan, out)
    crop(src, out, "all", log=quiet)
    assert plan["split"]["axis"] == "x" and len(plan["pieces"]) >= 3
    for p in plan["pieces"]:
        x = raw(out / "pieces" / f"{p['id']}.laz")["X"].astype(np.int64)
        assert x.min() >= p["lo_int"] and x.max() < p["hi_int"] and len(x) == p["points"]


@pytest.mark.parametrize("spec,total,expect", [(None, 4, [1, 2, 3, 4]), ("all", 3, [1, 2, 3]), ("1", 4, [1]), ("1-3", 5, [1, 2, 3]),
                                               ("1,4,6-7", 8, [1, 4, 6, 7]), (" 2 , 2 ", 3, [2])])
def test_parse_pieces(spec, total, expect):
    assert parse_pieces(spec, total) == expect


@pytest.mark.parametrize("spec", ["0", "5", "3-1", "a", "1-", "1,,2", "-2"])
def test_parse_pieces_rejects(spec):
    with pytest.raises(CropError):
        parse_pieces(spec, 4)
