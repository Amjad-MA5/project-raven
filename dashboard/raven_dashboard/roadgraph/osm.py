"""Build a dashboard centerline graph from OpenStreetMap with OSMnx."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Polygon
from shapely.ops import transform

from .export import write_graph_json
from .graph import Node
from .raster import Frame
from .stretches import Stretch

# Include service roads and mapped construction on the K158 site.
EXCLUDED = "abandoned|bridleway|corridor|cycleway|elevator|escape|footway|path|pedestrian|platform|proposed|raceway|rest_area|steps|track"
FILTER = f'["highway"]["highway"!~"^({EXCLUDED})$"]["area"!="yes"]'
ATTRIBUTION = "© OpenStreetMap contributors"


def _download(ox, outline, xml):
    if xml is None:
        return ox.graph.graph_from_polygon(outline, simplify=False, retain_all=True,
                                           truncate_by_edge=True, custom_filter=FILTER)
    tree = ElementTree.parse(xml)
    root = tree.getroot()
    for way in root.findall("way"):
        tags = {tag.attrib["k"]: tag.attrib["v"] for tag in way.findall("tag")}
        if "highway" not in tags or tags["highway"] in EXCLUDED.split("|") or tags.get("area") == "yes":
            root.remove(way)
    with TemporaryDirectory() as temp:
        filtered = Path(temp) / "roads.osm"
        tree.write(filtered, encoding="utf-8", xml_declaration=True)
        return ox.graph.graph_from_xml(filtered, simplify=False, retain_all=True)


def build(src, out, *, osm_xml=None):
    import networkx as nx
    import osmnx as ox
    from tif_loader import TifSource

    source = TifSource(src)
    try:
        if not source.crs or not source.crs.is_projected or source.crs.linear_units_factor[1] != 1:
            raise ValueError("OSM road graphs require an orthophoto in a projected CRS with metre units")
        affine = source.transform
        footprint = Polygon([affine * xy for xy in
                             [(0, 0), (source.width, 0), (source.width, source.height), (0, source.height)]])
        to_wgs84 = Transformer.from_crs(source.crs, 4326, always_xy=True)
        outline = transform(to_wgs84.transform, footprint.buffer(150))
        way_tags = ox.settings.useful_tags_way
        ox.settings.useful_tags_way = [*way_tags, "construction"]
        try:
            graph = _download(ox, outline, osm_xml)
        finally:
            ox.settings.useful_tags_way = way_tags
        graph = ox.simplification.simplify_graph(graph, edge_attrs_differ=["osmid"], remove_rings=False)
        graph = ox.projection.project_graph(graph, to_crs=source.crs)
        graph = ox.convert.to_undirected(graph)
        frame = Frame.covering(source.width, source.height, 16)
        inverse = ~frame.transform(affine)

        topology = nx.MultiGraph()
        records = {}

        def xy(node):
            return graph.nodes[node]["x"], graph.nodes[node]["y"]

        for u, v, key, tags in sorted(graph.edges(keys=True, data=True)):
            line = tags.get("geometry")
            if line is None:
                line = LineString([xy(u), xy(v)])
            endpoints = {xy(u): ("osm", u), xy(v): ("osm", v)}
            clipped = line.intersection(footprint)
            for part in getattr(clipped, "geoms", [clipped]):
                if part.geom_type != "LineString" or part.length <= 0:
                    continue
                coords = list(part.coords)
                ends = [endpoints.get(p, ("boundary", u, v, key, *p)) for p in (coords[0], coords[-1])]
                ids = []
                for endpoint, point in zip(ends, (coords[0], coords[-1])):
                    if endpoint not in records:
                        records[endpoint] = Node(len(records) + 1, *map(float, inverse * point), "end", 0)
                    ids.append(records[endpoint].id)
                topology.add_edge(*ids, path=np.array([inverse * p for p in coords]), length=part.length,
                                  tags={k: tags[k] for k in ("osmid", "name", "ref", "highway", "construction",
                                                              "access", "bridge", "tunnel") if k in tags})

        if not topology.number_of_edges():
            raise ValueError("no mapped OSM road centerlines intersect this orthophoto")
        components = {node: i for i, group in enumerate(nx.connected_components(topology), 1) for node in group}
        nodes = {}
        for node in records.values():
            degree = topology.degree(node.id)
            kind = "junction" if degree > 2 else "end" if degree == 1 else "link"
            nodes[node.id] = replace(node, component=components[node.id], kind=kind)
        stretches = []
        metadata = {}
        for i, (u, v, data) in enumerate(topology.edges(data=True), 1):
            path = data["path"]
            if not np.allclose(path[0], (nodes[u].x, nodes[u].y), rtol=0, atol=1e-7):
                path = path[::-1]
            stretches.append(Stretch(i, i, 0, components[u], u, v, path, np.empty((0, 2)), data["length"]))
            metadata[i] = data["tags"]

        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        write_graph_json(out, source, frame, stretches, nodes, osm={
            "attribution": ATTRIBUTION, "license_url": "https://www.openstreetmap.org/copyright",
            "edges": metadata,
        })
        return len(stretches), len(nodes)
    finally:
        source.close()
