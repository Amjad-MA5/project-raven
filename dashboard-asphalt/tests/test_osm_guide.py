"""The dashboard always loads an OSM guide: when it is reused, built or refused (stand-in builder, no network)."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from raven_dashboard.__main__ import load_osm_graph, register_segmenters

TRANSFORM = [0.025, 0.0, 390000.0, 0.0, -0.025, 5882000.0]


def raster(width=1000):
    return SimpleNamespace(path="ortho.tif", width=width, height=800, info={"transform": TRANSFORM})


def write_graph(folder, width=1000, osm_data=True):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "graph.json").write_text(json.dumps({
        "source": {"name": "ortho.tif", "width": width, "height": 800, "crs": "EPSG:25832",
                   "transform": TRANSFORM, "resolution": 0.025},
        "frame": {"x0": 0, "y0": 0, "width": 63, "height": 50, "level": 16},
        "stretches": [], "nodes": [], **({"osm": {"edges": {}}} if osm_data else {})}))


def stand_in(monkeypatch, build):
    """Replace the OSMnx builder module, which needs the sam3 environment and the network."""
    monkeypatch.setitem(sys.modules, "raven_dashboard.roadgraph.osm", SimpleNamespace(build=build))


@pytest.fixture
def builds(monkeypatch):
    calls = []

    def build(src, out, *, osm_xml=None):
        calls.append(osm_xml)
        write_graph(out)

    stand_in(monkeypatch, build)
    return calls


def test_a_missing_guide_is_built_once_and_then_reused(tmp_path, builds):
    for _ in range(2):
        assert load_osm_graph(raster(), tmp_path / "guide").osm is not None
    assert builds == [None]


def test_a_guide_of_another_grid_is_rebuilt(tmp_path, builds):
    write_graph(tmp_path, width=999)
    assert load_osm_graph(raster(), tmp_path).source["width"] == 1000
    assert builds == [None]


def test_a_saved_extract_replaces_the_cached_guide(tmp_path, builds):
    write_graph(tmp_path)
    load_osm_graph(raster(), tmp_path, "roads.osm")
    assert builds == ["roads.osm"]


def test_a_failed_build_stops_the_start(tmp_path, monkeypatch):
    def build(src, out, *, osm_xml=None):
        raise ConnectionError("offline")

    stand_in(monkeypatch, build)
    with pytest.raises(ValueError, match="--osm-xml"):
        load_osm_graph(raster(), tmp_path)


def test_a_segmented_graph_is_not_overwritten(tmp_path, builds):
    write_graph(tmp_path, osm_data=False)
    (tmp_path / "labels.tif").write_bytes(b"")
    with pytest.raises((ValueError, OSError)):
        load_osm_graph(raster(), tmp_path)
    assert builds == []


def test_sam3_is_registered_with_the_guide():
    sam3 = register_segmenters()["sam3"]
    assert sam3.display_name == "SAM 3 with OSM guide" and sam3.detect_vehicles
