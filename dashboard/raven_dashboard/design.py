"""The lines of a LandXML design surface, in raster pixel coordinates.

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
