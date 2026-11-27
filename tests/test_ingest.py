"""End-to-end tests of viz.ingest on small synthetic .laz files (needs the pinned PotreeConverter; fetched on first run)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import ROOT, sha256
from tests.synth import make_laz
from viz.ingest import catalog, config, converter, las_header, pipeline, verify


def cli(store, *args):
    return subprocess.run([sys.executable, "-m", "viz.ingest", "--store", str(store.root), *args], cwd=ROOT, capture_output=True,
                          text=True, stdin=subprocess.DEVNULL, timeout=300)


# ---------- ids ----------
def test_default_id_and_validation():
    assert config.default_id("K158_2026-11-05.laz") == "k158-2026-11-05"
    assert config.default_id("/x/My File (v2).copc.laz") == "my-file-v2"
    assert config.default_id("a.las") == "a"
    for bad in ("", "../etc", "A", "-x", "a/b", "x" * 65, "sp ace"):
        with pytest.raises(ValueError):
            config.check_id(bad)
    assert config.check_id("a.b_c-1") == "a.b_c-1"


# ---------- header handling ----------
def test_scan_and_normalized_copy(tight, tmp_path):
    info = las_header.inspect(tight)
    assert info.version == "1.4" and info.point_format == 7 and info.point_count == 100_000
    lo, hi, n = las_header.scan_extents(tight)
    assert n == 100_000
    assert las_header.header_error_m(info, lo, hi) == pytest.approx(7.4e-5, abs=1e-6)   # the injected error
    before = sha256(tight)
    dst = tmp_path / "copy.laz"
    pad = las_header.write_normalized_copy(tight, dst, info, lo, hi)
    assert pad["pad_scale_steps"] == 0.5
    assert sha256(tight) == before                                                       # source untouched
    sc, off = np.array(info.scale), np.array(info.offset)
    with las_header.laspy.open(str(dst)) as g:
        assert np.allclose(g.header.mins, (lo - 0.5) * sc + off, atol=1e-9)
        assert np.allclose(g.header.maxs, (hi + 0.5) * sc + off, atol=1e-9)
    with las_header.laspy.open(str(tight)) as a, las_header.laspy.open(str(dst)) as b:   # point data identical
        pa, pb = a.read(), b.read()
        for name in ("X", "Y", "Z", "intensity", "gps_time", "red"):
            assert np.array_equal(np.asarray(pa[name]), np.asarray(pb[name]))


def test_unnormalised_conversion_jitters(store, valid, tmp_path):
    """Characterisation: WHY the header is always normalised. With a valid header whose minimum sits on the integer grid, the converter
    rounds about half the points one step (0.1 mm) lower. Pinned to PotreeConverter 2.1.2."""
    converter.ensure_converter(store, lambda m: None)
    out = tmp_path / "raw"
    converter.run_converter(store, valid, out, log=lambda m: None)
    meta = json.loads((out / "metadata.json").read_text())
    nodes = verify.parse_hierarchy(out, meta)
    mm = np.memmap(out / "octree.bin", dtype=np.uint8, mode="r")
    xo = np.sort(np.concatenate([np.array(mm[v[1]:v[1] + v[2]]).view(verify.NODE_DTYPE)["X"].astype(np.int64) for v in nodes.values()]))
    with las_header.laspy.open(str(valid)) as f:
        xs = np.sort(np.asarray(f.read().X).astype(np.int64))
    d = int(round((las_header.inspect(valid).offset[0] - meta["offset"][0]) / meta["scale"][0]))
    off_by_one = int(np.count_nonzero(xo != xs + d))
    assert off_by_one > 0.01 * len(xs), "expected visible rounding jitter without normalisation (if this fails, the converter changed)"


# ---------- add + verify ----------
def test_add_tight_header(ingested, store, tight):
    e = ingested["entries"]["tight"]
    assert e["id"] == "tight-header" and e["points"] == 100_000
    assert e["normalize"]["header_was_valid"] is False
    assert e["normalize"]["header_error_m"] == pytest.approx(7.4e-5, abs=1e-6)
    assert e["verify"]["status"] == "pass"
    assert e["octree_bytes"] == 37 * 100_000
    stored = catalog.get(store, "tight-header")
    assert stored["verify"]["status"] == "pass" and stored["verify"]["detail"]["joint_identical"] is True
    assert all(stored["verify"]["detail"]["fields"].values())


def test_add_valid_header_is_also_exact(ingested):
    e = ingested["entries"]["valid"]
    assert e["normalize"]["header_was_valid"] is True and e["normalize"]["header_error_m"] == 0
    assert e["verify"]["status"] == "pass"            # exact even though the header was fine: normalisation is unconditional


def test_offset_is_grid_aligned(ingested, store):
    for key in ("tight", "valid"):
        e = ingested["entries"][key]
        meta = json.loads((store.dataset_dir(e["id"]) / "metadata.json").read_text())
        steps = (np.array(meta["offset"]) - np.array(e["source"]["offset"])) / np.array(e["source"]["scale"])
        assert np.allclose(steps, e["normalize"]["min_integer"], atol=1e-6)


def test_sources_never_modified_and_no_leftovers(ingested, tight, valid, store):
    assert sha256(tight) == ingested["sha_before"]["tight"]
    assert sha256(valid) == ingested["sha_before"]["valid"]
    assert list(store.tmp.iterdir()) == []
    for job in pipeline.list_jobs(store):
        log = (store.jobs / f"{job['job']}.log").read_text().strip().splitlines()
        assert log[-1].endswith("DONE") or "FAILED" in log[-1]       # every job log ends with an explicit marker


def test_duplicate_refused_and_force_replaces(ingested, store, tight):
    with pytest.raises(pipeline.IngestError, match="already exists"):
        pipeline.add(tight, store)
    count = len(catalog.load(store)["datasets"])
    e2 = pipeline.add(tight, store, force=True)
    assert len(catalog.load(store)["datasets"]) == count
    assert e2["created"] >= ingested["entries"]["tight"]["created"]
    assert (store.dataset_dir("tight-header") / "octree.bin").stat().st_size == 37 * 100_000
    assert list(store.tmp.iterdir()) == []


def test_failures_leave_nothing_behind(store, tmp_path, monkeypatch, tight):
    bad = tmp_path / "not_a_laz.laz"
    bad.write_bytes(b"hello world")
    with pytest.raises(pipeline.IngestError, match="LASF"):
        pipeline.add(bad, store)
    assert not store.dataset_dir("not-a-laz").exists() and catalog.get(store, "not-a-laz") is None

    def boom(*a, **k):
        raise converter.ConverterError("boom")
    monkeypatch.setattr(converter, "run_converter", boom)
    with pytest.raises(pipeline.IngestError, match="boom"):
        pipeline.add(tight, store, dataset_id="will-fail")
    assert not store.dataset_dir("will-fail").exists() and catalog.get(store, "will-fail") is None
    assert list(store.tmp.iterdir()) == []
    last = sorted(store.jobs.glob("will-fail-*.log"))[-1].read_text().strip().splitlines()[-1]
    assert last.endswith("FAILED: boom")
    state = json.loads(sorted(store.jobs.glob("will-fail-*.json"))[-1].read_text())
    assert state["state"] == "failed" and state["error"] == "boom"


# ---------- verify catches damage ----------
def test_verify_detects_corruption(store, tight):
    pipeline.add(tight, store, dataset_id="corrupt-me")
    path = store.dataset_dir("corrupt-me") / "octree.bin"
    with open(path, "r+b") as fh:                    # first point of the root node: byte 12 is its intensity (low byte)
        fh.seek(12)
        b = fh.read(1)
        fh.seek(12)
        fh.write(bytes([b[0] ^ 0xFF]))
    r = verify.verify_dataset(store, "corrupt-me", log=lambda m: None)
    assert r["status"] == "fail"
    assert r["detail"]["joint_identical"] is False
    bad = [k for k, v in r["detail"]["fields"].items() if not v]
    assert bad == ["intensity"]


def test_verify_skips_when_source_is_gone(store, tight, tmp_path):
    moved = make_laz(tmp_path / "Gone_Soon.laz", n=20_000, seed=9)
    pipeline.add(moved, store)
    moved.unlink()
    r = verify.verify_dataset(store, "gone-soon", log=lambda m: None)
    assert r["status"] == "skipped" and "not found" in r["detail"]["reason"]


# ---------- CLI ----------
def test_cli_list_remove_status(ingested, store, tmp_path):
    src = make_laz(tmp_path / "Cli_Item.laz", n=20_000, seed=5)
    pipeline.add(src, store)
    out = cli(store, "list")
    assert out.returncode == 0 and "cli-item" in out.stdout and "tight-header" in out.stdout
    assert json.loads(cli(store, "list", "--json").stdout)["datasets"]
    refuse = cli(store, "remove", "cli-item")                       # non-interactive, no --yes
    assert refuse.returncode == 1 and store.dataset_dir("cli-item").exists()
    before = sha256(src)
    ok = cli(store, "remove", "cli-item", "--yes")
    assert ok.returncode == 0 and not store.dataset_dir("cli-item").exists() and catalog.get(store, "cli-item") is None
    assert src.exists() and sha256(src) == before                   # the source .laz is never deleted
    assert cli(store, "remove", "cli-item", "--yes").returncode == 1
    assert cli(store, "remove", "../etc", "--yes").returncode == 1
    st = cli(store, "status")
    assert st.returncode == 0 and "done" in st.stdout


def test_cli_detached_add(store, tmp_path):
    src = make_laz(tmp_path / "Detached.laz", n=20_000, seed=6)
    out = cli(store, "add", str(src), "--detach", "--verify")
    assert out.returncode == 0 and "started job detached-" in out.stdout
    deadline = time.time() + 120
    state = None
    while time.time() < deadline:
        state = next((j for j in pipeline.list_jobs(store) if j["id"] == "detached"), None)
        if state and state["state"] in ("done", "failed"):
            break
        time.sleep(1)
    assert state and state["state"] == "done", state
    assert catalog.get(store, "detached")["verify"]["status"] == "pass"
    log = (store.jobs / f"{state['job']}.log").read_text().strip().splitlines()
    assert log[-1].endswith("DONE")


# ---------- regression: real-world UTM magnitudes ----------
def test_verify_with_real_utm_magnitudes(store, tmp_path):
    """The real K158 file has offsets like 5881754.0 and minimum integers like 3299: the aligned octree offset (5881754.3299) is not exactly
    representable as a double (spacing about 1 nm there), so the grid-alignment check must tolerate float noise. Round-number offsets in the
    other tests hid this once."""
    src = make_laz(tmp_path / "Utm_Magnitude.laz", n=50_000, seed=7, offset=(389098.0, 5881754.0, -13.0), int_min=(3700, 3299, 1400))
    e = pipeline.add(src, store, verify=True)
    assert e["normalize"]["min_integer"] == [3700, 3299, 1400]
    assert e["verify"]["status"] == "pass", e["verify"]
    assert e["verify"]["detail"]["joint_identical"] is True
    assert e["verify"]["detail"]["offset_misalignment_steps"] < 1e-3
