"""Verify must pass an intact run and must catch each kind of damage with the check that is meant to catch it.

Content damage is applied together with a repaired manifest (size, SHA-256, point count), so the file-level checks stay green and only the
comparison against the source can notice.
"""
from __future__ import annotations

import json

import laspy
import numpy as np
import pytest

from conftest import quiet
from laz_loader.crop import crop, load_manifest
from laz_loader.lasio import sha256_file
from laz_loader.plan import load_plan, write_plan, make_plan
from laz_loader.verify import summarize, verify_run


def run_verify(run):
    return verify_run(run, log=quiet)


def failed_checks(res, pid):
    return sorted(k for k, ok in res["pieces"][pid]["checks"].items() if not ok)


def rewrite(run, pid, edit):
    """Write piece `pid` again after edit(las), then repair its manifest entry."""
    f = run / "pieces" / f"{pid}.laz"
    las = laspy.read(str(f))
    edit(las)
    las.write(str(f))
    man = json.loads((run / "manifest.json").read_text())
    for e in man["pieces"]:
        if e["id"] == pid:
            e.update(bytes=f.stat().st_size, sha256=sha256_file(f), points=int(laspy.open(str(f)).header.point_count))
    (run / "manifest.json").write_text(json.dumps(man))


def test_intact_run_passes_completely(run_dir):
    res = run_verify(run_dir)
    assert res["status"] == "pass" and res["problems"] == []
    assert res["complete_partition"] is True and res["points_in_pieces"] == res["points_in_source"] == 60_000
    assert all(all(p["checks"].values()) for p in res["pieces"].values())
    assert json.loads((run_dir / "verify.json").read_text())["status"] == "pass"
    assert "pass" in summarize(res).lower()


def test_partial_run_passes_but_is_not_a_complete_partition(tmp_path, source, run_dir):
    out = tmp_path / "top-only"
    write_plan(load_plan(run_dir), out)
    crop(source, out, "1", log=quiet)
    res = run_verify(out)
    assert res["status"] == "pass" and res["complete_partition"] is False and res["pieces_on_disk"] == 1


def test_dropped_point_is_caught(run_dir):
    rewrite(run_dir, "p02", lambda las: setattr(las, "points", las.points[1:]))
    res = run_verify(run_dir)
    assert res["status"] == "fail" and "checksum_equals_source_band" in failed_checks(res, "p02")
    assert res["complete_partition"] is False


def test_altered_value_is_caught_by_the_checksum_alone(run_dir):
    def edit(las):
        v = np.array(las.intensity)
        v[5] ^= 1
        las.intensity = v
    rewrite(run_dir, "p03", edit)
    res = run_verify(run_dir)
    assert res["status"] == "fail" and failed_checks(res, "p03") == ["checksum_equals_source_band"]


def test_duplicate_and_loss_with_same_count_is_caught(run_dir):
    def edit(las):
        idx = np.arange(len(las.points))
        idx[1] = 0                                                                      # point 0 twice, point 1 lost; count unchanged
        las.points = las.points[idx]
    rewrite(run_dir, "p01", edit)
    res = run_verify(run_dir)
    assert res["status"] == "fail" and "checksum_equals_source_band" in failed_checks(res, "p01")
    assert res["points_in_pieces"] == res["points_in_source"]


def test_point_moved_across_a_band_edge_is_caught(run_dir):
    lo = load_plan(run_dir)["pieces"][1]["lo_int"]
    def edit(las):
        y = np.array(las.Y)
        y[0] = lo - 7                                                                    # now belongs to the band below p02
        las.Y = y
    rewrite(run_dir, "p02", edit)
    res = run_verify(run_dir)
    assert res["status"] == "fail" and "all_points_in_band" in failed_checks(res, "p02")


def test_missing_piece_file_is_caught(run_dir):
    (run_dir / "pieces" / "p02.laz").unlink()
    res = run_verify(run_dir)
    assert res["status"] == "fail" and "file_exists" in failed_checks(res, "p02")
    assert any("p02" in p for p in res["problems"])


def test_flipped_byte_is_caught_without_crashing(run_dir):
    f = run_dir / "pieces" / "p01.laz"
    data = bytearray(f.read_bytes())
    data[len(data) // 2] ^= 0xFF
    f.write_bytes(bytes(data))
    res = run_verify(run_dir)
    assert res["status"] == "fail" and "sha256_matches_manifest" in failed_checks(res, "p01")


def test_header_box_that_misses_points_is_caught(run_dir):
    import struct                                                                       # shrink the header's max corner by 1 m on every axis
    f = run_dir / "pieces" / "p04.laz"
    with laspy.open(str(f)) as fh:
        mx, mn = np.array(fh.header.maxs), np.array(fh.header.mins)
    with open(f, "r+b") as fh:
        fh.seek(179)
        fh.write(struct.pack("<6d", mx[0] - 1, mn[0], mx[1] - 1, mn[1], mx[2] - 1, mn[2]))
    man = json.loads((run_dir / "manifest.json").read_text())
    for e in man["pieces"]:
        if e["id"] == "p04":
            e.update(bytes=f.stat().st_size, sha256=sha256_file(f))
    (run_dir / "manifest.json").write_text(json.dumps(man))
    res = run_verify(run_dir)
    assert res["status"] == "fail" and "header_box_contains_points" in failed_checks(res, "p04")


def test_missing_source_is_reported_as_unverified_not_pass(run_dir):
    plan = load_plan(run_dir)
    plan["source"]["path"] = str(run_dir / "gone.laz")
    (run_dir / "plan.json").write_text(json.dumps(plan))
    res = run_verify(run_dir)
    assert res["status"] == "unverified" and res["source_compared"] is False and res["complete_partition"] is False
    assert res["problems"] == [] and "not compared" in summarize(res)


def test_changed_source_is_reported_as_unverified_not_pass(run_dir):
    plan = load_plan(run_dir)
    plan["source"]["sha256"] = "0" * 64                                                  # the file on disk no longer is the planned one
    (run_dir / "plan.json").write_text(json.dumps(plan))
    assert run_verify(run_dir)["status"] == "unverified"


def test_unverified_run_still_fails_on_piece_damage(run_dir):
    plan = load_plan(run_dir)
    plan["source"]["path"] = str(run_dir / "gone.laz")
    (run_dir / "plan.json").write_text(json.dumps(plan))
    (run_dir / "pieces" / "p01.laz").unlink()
    assert run_verify(run_dir)["status"] == "fail"


def test_problems_are_reported_in_words(run_dir):
    (run_dir / "pieces" / "p03.laz").unlink()
    assert "p03" in summarize(run_verify(run_dir))
