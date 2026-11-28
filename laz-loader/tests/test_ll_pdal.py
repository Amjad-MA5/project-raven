"""PDAL layer: PDAL is the independent oracle (its reader, crop and filters against ours), plus the in-memory pipelines, COPC and info."""
from __future__ import annotations

import io
import json
import subprocess
import sys

import laspy
import numpy as np
import pytest

pdal = pytest.importorskip("pdal")

from conftest import ROOT  # noqa: E402
from test_ll_source import canon, same_points, whole  # noqa: E402
from laz_loader import Batch, CopcSource, LazSource, PdalError  # noqa: E402
from laz_loader import pdal_tools as pt  # noqa: E402


def box(src, x, y, w, h):
    return (src.offset[0] + x, src.offset[1] + y, src.offset[0] + x + w, src.offset[1] + y + h)


def rows(arr):
    return np.ascontiguousarray(arr).view(np.dtype((np.void, arr.dtype.itemsize))).ravel()


ALL = ["pf0", "pf1", "pf2", "pf3", "pf6", "pf7", "pf8", "y", "tiles", "plain"]


# --------------------------------------------------------------------------------------------------------- the mapping
@pytest.mark.parametrize("key", ALL)
def test_mapping_between_las_records_and_pdal_dimensions_is_lossless(sources, key):
    src = sources[key]
    b = src.window(box(src, 40, 50, 120, 140))
    assert len(b) > 50
    back = pt.records_from_pdal(pt.pdal_array(b), b.header)
    assert back.dtype == b.array.dtype and np.array_equal(back, b.array), "every field of every point survives the trip through PDAL's dimensions"


# ------------------------------------------------------------------------------------------------------ PDAL as a reader
@pytest.mark.parametrize("key", ALL)
def test_pdal_backend_reads_the_same_points_as_laspy(files, sources, key):
    p = LazSource(files[key], index=sources[key].index_file, backend="pdal")
    for bx in ((40, 50, 120, 140), (150, 200, 60, 60)):
        got, want = p.window(box(p, *bx)), sources[key].window(box(p, *bx))
        assert len(got) == len(want) > 0 and np.array_equal(canon(got.array), canon(want.array)), (key, bx)


def test_unknown_backend_is_refused(files):
    with pytest.raises(ValueError):
        LazSource(files["y"], backend="gdal")


def pdal_crop(path, bx, step):
    """readers.las + filters.crop over the WHOLE file (no index): PDAL's inclusive edges placed half a step off the grid give our half-open set."""
    x0, y0, x1, y1 = bx
    h = step / 2
    stages = [{"type": "readers.las", "filename": str(path), "use_eb_vlr": True, "nosrs": True},
              {"type": "filters.crop", "bounds": f"([{x0 - h[0]},{x1 - h[0]}],[{y0 - h[1]},{y1 - h[1]}])"}]
    p = pdal.Pipeline(json.dumps(stages))
    p.execute()
    return p.arrays[0]


@pytest.mark.parametrize("key", ["y", "tiles", "random", "pf3", "pf6", "plain"])
def test_window_equals_pdal_crop_of_the_whole_file(files, sources, key):
    src = sources[key]
    for bx in (box(src, 30, 40, 90, 110), box(src, 200, 250, 70, 80)):
        want = pt.records_from_pdal(pdal_crop(files[key], bx, src.scale[:2]), src.header)
        got = src.window(bx)
        assert len(got) == len(want) > 0, f"{key} {bx}: {len(got)} vs PDAL {len(want)}"
        assert same_points(got.array, want, src.header), f"{key}: same count but different records"


# ----------------------------------------------------------------------------------------------------- PDAL on a Batch
def small(sources, key="y", x=40, y=60, w=90, h=100):
    src = sources[key]
    return src.window(box(src, x, y, w, h))


def test_a_pdal_range_filter_selects_exactly_what_numpy_selects(sources):
    b = small(sources)
    z = b.xyz()[:, 2]
    lo, hi = 0.0005, 20.0005
    out = b.pdal({"type": "filters.range", "limits": f"Z[{lo}:{hi})"})
    want = b.array[(z >= lo) & (z < hi)]
    assert 0 < len(out) < len(b) and np.array_equal(out.array, want), "same points, same records, same order"
    assert out.info["pdal"] == ["filters.range"] and out.info["points_before_pdal"] == len(b)


def test_outlier_preset_removes_injected_points_and_keeps_original_records(sources):
    b = small(sources).take(slice(None))
    b.array["X"][:5] += (np.arange(5, dtype=np.int64) + 1).astype(np.int32) * 40_000_000          # kilometres away
    injected = rows(b.array[:5])
    out = b.pdal("outlier")
    assert not np.isin(injected, rows(out.array)).any(), "all five injected points are gone"
    assert np.isin(rows(out.array), rows(b.array)).all(), "what is left are the original records, untouched"
    assert len(b) - 5 - len(out) < 0.02 * len(b), "uniform data: hardly any false outliers"


def test_voxel_and_sample_presets_thin_with_original_points(sources):
    b = small(sources)
    v = b.pdal("voxel:2")
    assert 0 < len(v) < len(b) and np.isin(rows(v.array), rows(b.array)).all()
    ours = len(b.voxel_downsample(2.0))
    assert 0.7 * ours < len(v) < 1.3 * ours, "PDAL's grid is anchored differently, so the count is close to ours, not equal"
    s = b.pdal("sample:3.0")
    assert 0 < len(s) < len(b) and np.isin(rows(s.array), rows(b.array)).all()
    xyz = s.xyz()
    d = np.sqrt(((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    assert d.min() >= 3.0 - 1e-6, "Poisson-disk sampling: no two points closer than the radius"
    with pytest.raises(PdalError, match="center"):
        b.pdal("voxel:2:center")
    with pytest.raises(PdalError):
        b.pdal("voxel")


def test_ground_hag_and_normals_presets(sources):
    b = small(sources, "pf7", 30, 40, 70, 70)
    g = b.pdal("ground")
    last = g.field("return_number") == g.field("number_of_returns")                  # SMRF classifies last and only returns (its default `returns`)
    cls, was = g.field("classification"), b.field("classification")
    assert len(g) == len(b) and last.any() and set(np.unique(cls[last])) <= {1, 2} and (cls == 2).any()
    assert np.array_equal(cls[~last], was[~last]), "points SMRF does not consider keep their class"
    assert np.array_equal(g.ints, b.ints) and not np.array_equal(cls, was)
    h = b.pdal("hag")
    assert "HeightAboveGround" in h.dimensions and np.isfinite(h.field("HeightAboveGround")).all() and len(h) == len(b)
    n = b.pdal("normals:12")
    nrm = np.stack([n.field("NormalX"), n.field("NormalY"), n.field("NormalZ")], axis=1)
    assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-3) and "Curvature" in n.dimensions
    assert np.array_equal(n.ints, b.ints), "normals add dimensions, they never move points"
    las = laspy.read(io.BytesIO(n.to_las_bytes()))
    assert "NormalX" in las.point_format.dimension_names and np.array_equal(np.asarray(las["NormalX"]), n.field("NormalX"))
    las2 = laspy.read(io.BytesIO(n.to_laz_bytes()))
    assert np.array_equal(np.asarray(las2["Curvature"]), n.field("Curvature"))


def test_stages_can_be_chained_and_mixed(sources):
    b = small(sources, "pf7")
    out = b.pdal(["outlier", {"type": "filters.range", "limits": "Z[0.0005:20.0005)"}, "voxel:1.5"])
    assert 0 < len(out) < len(b) and out.info["pdal"][-1] == "filters.voxeldownsize"


@pytest.mark.parametrize("spec", ["voxel:abc", "voxel", "voxel:0", "voxel:-1", "voxel:nan", "voxel:inf", "voxel:1e9", "voxel:1:center", "sample:x", "sample", "sample:0",
                                  "ground:zz", "ground:-3", "hag:0", "outlier:a", "outlier:0", "outlier:8:0", "outlier:8:3:9", "outlier:1.5", "normals:1.5",
                                  "normals:1", "normals:99999", "ground:1:2", "writers.las", "", ":", "voxel:0.1:first:x"])
def test_preset_arguments_are_validated(spec):
    with pytest.raises(PdalError):
        pt.resolve(spec)


@pytest.mark.parametrize("spec", ["outlier", "outlier:12", "outlier:12:2.5", "voxel:0.1", "voxel:0.1:first", "sample:0.5", "ground", "ground:2.5", "hag:1", "normals", "normals:12"])
def test_valid_presets_resolve(spec):
    stages, extras, copy_back = pt.resolve(spec)
    assert stages and all(isinstance(s, dict) and s["type"].startswith(("filters.",)) for s in stages)


def test_a_pipeline_that_keeps_nothing_returns_an_empty_batch_with_its_dimensions(sources):
    b = small(sources, "pf7")
    nothing = {"type": "filters.range", "limits": "Z[1e6:2e6]"}
    e = b.pdal([nothing])
    assert len(e) == 0 and e.array.dtype == b.array.dtype and e.header is not None
    e = b.pdal([nothing, "normals"])                                         # nothing survives the range filter, then the normals stage has no input
    full = b.pdal(["normals"])
    assert len(e) == 0 and len(full) == len(b)
    assert e.array.dtype == full.array.dtype, "an empty result carries the same dimensions as a non-empty one, so batches still concatenate"
    assert len(Batch.concat([full, e])) == len(full)


def test_run_stages_survives_pdal_returning_no_array(sources, monkeypatch):
    b = small(sources, "pf7")
    full = b.pdal(["normals"])
    monkeypatch.setattr(pt, "first_array", lambda pipe: None)
    e = b.pdal(["normals"])
    assert len(e) == 0 and e.array.dtype == full.array.dtype


def test_a_stage_that_moves_points_is_refused(sources):
    b = small(sources)
    shift = {"type": "filters.transformation", "matrix": "1 0 0 1.0  0 1 0 0  0 0 1 0  0 0 0 1"}
    with pytest.raises(PdalError, match="moved points"):
        b.pdal(shift)
    with pytest.raises(PdalError, match="unknown preset"):
        b.pdal("nonsense")
    assert b.pdal("outlier", extras=()) is not None and Batch.empty(b.header).pdal("outlier") is not None


def test_the_batch_is_not_modified_by_pdal(sources):
    b = small(sources)
    before = b.array.copy()
    b.pdal("normals")
    b.pdal("ground")
    assert np.array_equal(b.array, before)


# ----------------------------------------------------------------------------------------------------------------- info
def test_pdal_info_matches_the_file(files, sources):
    info = pt.pdal_info(files["pf7"])
    assert info["num_points"] == len(sources["pf7"]) and "Intensity" in info["dimensions"] and "X" in info["dimensions"]
    st = pt.pdal_info(files["pf7"], stats=True)["stats"]
    idx = sources["pf7"].index
    sc, off = sources["pf7"].scale, sources["pf7"].offset
    assert st["X"]["count"] == len(sources["pf7"])
    assert abs(st["X"]["minimum"] - (idx.lo[:, 0].min() * sc[0] + off[0])) < 1e-6 and abs(st["Y"]["maximum"] - (idx.hi[:, 1].max() * sc[1] + off[1])) < 1e-6


# ----------------------------------------------------------------------------------------------------------------- COPC
@pytest.fixture(scope="module")
def copc_file(files, tmp_path_factory):
    out = tmp_path_factory.mktemp("copc") / "tiles.copc.laz"
    pt.build_copc(files["tiles"], out, log=lambda *_: None)
    return out


def test_copc_copy_keeps_scale_offset_crs_and_every_point(files, sources, copc_file):
    with laspy.open(str(copc_file)) as f, laspy.open(str(files["tiles"])) as g:
        assert np.array_equal(f.header.scales, g.header.scales) and np.array_equal(f.header.offsets, g.header.offsets), "forward='all' keeps the quantisation"
        assert f.header.parse_crs().to_epsg() == 25832 and f.header.point_count == g.header.point_count
    whole_copc = CopcSource(copc_file).window((-1e9, -1e9, 1e9, 1e9))
    assert len(whole_copc) == len(sources["tiles"]) and whole_copc.checksum() == sources["tiles"].window((-1e9, -1e9, 1e9, 1e9)).checksum()


def test_copc_source_windows_equal_the_original_windows(sources, copc_file):
    c = CopcSource(copc_file)
    src = sources["tiles"]
    assert "copc" in repr(c).lower() and len(c) == len(src)
    for bx in (box(src, 30, 40, 80, 90), box(src, 120, 200, 40, 60), box(src, 0, 0, 1, 1)):
        got, want = c.window(bx), src.window(bx)
        assert len(got) == len(want) and same_points(got.array, want.array, src.header), bx


def test_copc_window_without_points_is_an_empty_batch(sources, copc_file):
    c = CopcSource(copc_file)
    far = (c.offset[0] + 1e5, c.offset[1] + 1e5, c.offset[0] + 1e5 + 50, c.offset[1] + 1e5 + 50)   # 100 km from the data
    for kw in ({}, {"resolution": 4.0}, {"z": (1e6, 1e6 + 1)}):
        e = c.window(far, **kw)
        assert len(e) == 0 and e.array.dtype == sources["tiles"].window((-1e9, -1e9, 1e9, 1e9)).array.dtype and e.info["copc"]
    assert len(c.window(box(sources["tiles"], 50, 60, 60, 60), z=(1e6, 1e6 + 1))) == 0, "inside the footprint but outside the height range"


def test_copc_resolution_gives_a_thinner_subset(sources, copc_file):
    c = CopcSource(copc_file)
    src = sources["tiles"]
    bx = box(src, 20, 30, 200, 250)
    full, coarse, coarser = c.window(bx), c.window(bx, resolution=4.0), c.window(bx, resolution=16.0)
    assert 0 < len(coarser) <= len(coarse) < len(full)
    assert np.isin(rows(coarse.array), rows(full.array)).all(), "an overview is a subset of the full window"


def test_laz_source_also_reads_copc_files_through_its_index(files, sources, copc_file, tmp_path):
    s = LazSource(copc_file, index="build", cache_dir=tmp_path)
    assert s.info["copc"] and s.info["variable"] and s.index is not None
    bx = box(s, 50, 60, 100, 110)
    assert same_points(s.window(bx).array, sources["tiles"].window(bx).array, s.header)


def test_output_of_a_copc_source_is_not_labelled_copc(copc_file):
    b = CopcSource(copc_file).window(box(CopcSource(copc_file), 50, 60, 60, 60))
    las = laspy.read(io.BytesIO(b.to_laz_bytes()))
    names = [type(v).__name__ for v in las.header.vlrs] + [type(v).__name__ for v in (las.header.evlrs or [])]
    assert not any("Copc" in n for n in names), names


def test_copc_builder_guards(files, tmp_path, monkeypatch):
    out = tmp_path / "x.copc.laz"
    monkeypatch.setattr(pt, "mem_available", lambda: 10_000_000)                          # pretend only 10 MB are free
    with pytest.raises(PdalError, match=r"GB of RAM.*85 %"):                                   # the message names the margin, so it never reads "needs 9.7 but only 9.8 available"
        pt.build_copc(files["tiles"], out, log=lambda *_: None)
    assert not out.exists() and not list(tmp_path.glob("*.part"))
    pt.build_copc(files["pf7"], out, ignore_ram_guard=True, log=lambda *_: None)          # explicit override
    assert out.is_file() and not list(tmp_path.glob("*.part"))
    with pytest.raises(PdalError, match="exists"):
        pt.build_copc(files["pf7"], out, ignore_ram_guard=True, log=lambda *_: None)
    with pytest.raises(PdalError, match="copc.laz"):
        pt.build_copc(files["pf7"], tmp_path / "y.laz", ignore_ram_guard=True, log=lambda *_: None)


def test_not_a_copc_file_is_refused(files):
    with pytest.raises(PdalError, match="not a COPC"):
        CopcSource(files["y"])


# ------------------------------------------------------------------------------------------------------------------ CLI
def ll(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "laz_loader", *map(str, args)], cwd=cwd or ROOT, capture_output=True, text=True, timeout=180)


def test_cli_pdal_info_copc_and_batch_presets(files, tmp_path):
    cache = tmp_path / "c"
    ll("index", files["tiles"], "--cache-dir", cache)
    i = ll("info", files["tiles"], "--pdal", "--cache-dir", cache)
    assert i.returncode == 0 and "PDAL readers.las: 230,000 points" in i.stdout and "dimensions" in i.stdout
    out = tmp_path / "t.copc.laz"
    c = ll("copc", files["tiles"], "--out", out)
    assert c.returncode == 0 and out.is_file() and "wrote" in c.stdout
    again = ll("copc", files["tiles"], "--out", out)
    assert again.returncode == 1 and "exists" in again.stderr
    wb = "389050,5881050,389150,5881150"
    plain = ll("batch", files["tiles"], "--window", wb, "--cache-dir", cache)
    cleaned = ll("batch", files["tiles"], "--window", wb, "--pdal", "voxel:2", "--cache-dir", cache)
    assert plain.returncode == 0 and cleaned.returncode == 0
    n = lambda s: int(s.stdout.splitlines()[1].split()[1].replace(",", ""))
    assert 0 < n(cleaned) < n(plain)
    r = ll("batch", files["tiles"], "--random", "2", "--size", "30", "--pdal", "outlier", "--cache-dir", cache)
    assert r.returncode == 0 and "2 batch(es)" in r.stdout
    bad = ll("batch", files["tiles"], "--window", wb, "--pdal", "nonsense", "--cache-dir", cache)
    assert bad.returncode == 1 and "unknown preset" in bad.stderr
