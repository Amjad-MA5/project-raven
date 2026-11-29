"""LandXML design surfaces: their lines in raster pixel coordinates, and their triangle meshes.

LandXML stores each point as ``northing easting elevation``. The file is assumed
to use the raster's coordinate system: the K158 files declare none.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def _local(element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def load_lines(path, source) -> list[dict]:
    """``[{"kind": "boundary" | "breakline", "points": [[x, y], ...]}, ...]``.

    Takes the boundaries (outer edges and holes, closed) and breaklines of every
    surface that has a triangle mesh. RIB's companion "lines" surface has none and
    repeats the same lines, so it is skipped.
    """
    path = Path(path)
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"{path.name} is not readable XML: {exc}") from None
    inverse = ~source.transform
    lines = []
    for surface in (e for e in root.iter() if _local(e) == "Surface"):
        if not any(_local(child) == "Definition" for child in surface):
            continue
        for element in surface.iter():
            kind = {"Boundary": "boundary", "Breakline": "breakline"}.get(_local(element))
            if kind is None:
                continue
            for child in element:
                if _local(child) != "PntList3D":
                    continue
                values = np.array((child.text or "").split(), dtype=float)
                if len(values) % 3 or not np.isfinite(values).all():
                    raise ValueError(f"{path.name}: a point list is not made of 'northing easting elevation' triples")
                if len(values) < 6:
                    continue
                northing, easting = values[0::3], values[1::3]
                x = inverse.a * easting + inverse.b * northing + inverse.c
                y = inverse.d * easting + inverse.e * northing + inverse.f
                points = np.round(np.column_stack((x, y)), 1)
                if kind == "boundary" and not np.array_equal(points[0], points[-1]):
                    points = np.vstack((points, points[:1]))
                lines.append({"kind": kind, "points": points.tolist()})
    if not lines:
        raise ValueError(f"{path.name} holds no surface boundaries or breaklines")
    if not any(0 <= x <= source.width and 0 <= y <= source.height for line in lines for x, y in line["points"]):
        raise ValueError(f"{path.name} lies entirely outside the raster: is it in the same coordinate system?")
    return lines


def load_triangles(path, source) -> np.ndarray:
    """The triangle meshes of a LandXML file as ``(n, 3, 3)``: corners of easting, northing, elevation.

    Faces marked invisible (``i="1"``) are left out. As for the lines, the file is assumed to
    use the raster's coordinate system.
    """
    path = Path(path)
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"{path.name} is not readable XML: {exc}") from None
    triangles = []
    for definition in (e for e in root.iter() if _local(e) == "Definition"):
        points, faces = {}, []
        for element in definition.iter():
            if _local(element) == "P":
                values = (element.text or "").split()
                if len(values) != 3:
                    raise ValueError(f"{path.name}: a mesh point is not a 'northing easting elevation' triple")
                points[element.get("id")] = (float(values[1]), float(values[0]), float(values[2]))
            elif _local(element) == "F" and element.get("i") != "1":
                faces.append((element.text or "").split())
        try:
            triangles.extend([points[a], points[b], points[c]] for a, b, c in faces)
        except (KeyError, ValueError):
            raise ValueError(f"{path.name}: a mesh face does not name three of its points") from None
    if not triangles:
        raise ValueError(f"{path.name} holds no triangle mesh")
    mesh = np.array(triangles, float)
    left, bottom, right, top = source.bounds
    low, high = mesh[..., :2].min(axis=(0, 1)), mesh[..., :2].max(axis=(0, 1))
    if low[0] > right or high[0] < left or low[1] > top or high[1] < bottom:
        raise ValueError(f"{path.name} lies entirely outside the raster: is it in the same coordinate system?")
    return mesh
