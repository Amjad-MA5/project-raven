"""Match image-derived road stretches to nearby OpenStreetMap edges."""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import LineString, Polygon
from shapely.strtree import STRtree
from skimage.morphology import disk


class OsmRoadGuide:
    """Use nearby OSM centerlines to focus road-mask segmentation and fill short occlusions."""

    def __init__(self, roads, source_transform, match_distance_m: float = 8.0):
        self.transform = tuple(source_transform)
        self.match_distance_m = match_distance_m
        self.edge_ids = []
        self.edge_indexes = {}
        self.edge_tags = {}
        lines = []
        for stretch in roads.stretches:
            coords = roads._world(stretch.path)
            if len(coords) < 2:
                continue
            self.edge_indexes[stretch.id] = len(lines)
            self.edge_ids.append(stretch.id)
            self.edge_tags[stretch.id] = roads.osm["edges"][str(stretch.id)]
            lines.append(LineString(coords))
        self.lines = lines
        self.tree = STRtree(lines) if lines else None

    def match(self, chip, stretches) -> dict[int, int]:
        """Return detected stretch labels matched to OSM edge IDs within a soft distance."""
        if self.tree is None:
            return {}
        a, b, c, d, e, f = self.transform
        x0, y0 = chip.core[:2]
        matched = {}
        for label, stretch in stretches.items():
            if len(stretch.path) < 2:
                continue
            raster = stretch.path * chip.level + (x0, y0)
            world = np.column_stack((a * raster[:, 0] + b * raster[:, 1] + c,
                                     d * raster[:, 0] + e * raster[:, 1] + f))
            detected = LineString(world)
            if detected.length <= 0:
                continue
            candidates = self.tree.query(detected.buffer(self.match_distance_m))
            sample_count = max(2, math.ceil(detected.length / 3.0))
            samples = [detected.interpolate(i / (sample_count - 1), normalized=True)
                       for i in range(sample_count)]
            best = None
            for index in candidates:
                edge = self.lines[int(index)]
                distances = np.fromiter((edge.distance(point) for point in samples), dtype=float)
                coverage = float(np.mean(distances <= self.match_distance_m))
                mean_distance = float(distances.mean())
                rank = (coverage, -mean_distance)
                if best is None or rank > best[0]:
                    best = rank, self.edge_ids[int(index)]
            if best is not None and best[0][0] >= 0.7 and -best[0][1] <= self.match_distance_m * 0.65:
                matched[label] = best[1]
        return matched

    def has_roads(self, chip, buffer_m: float = 10.0) -> bool:
        """Whether the OSM graph passes through or near this chip's core."""
        x0, y0, x1, y1 = chip.core
        a, b, c, d, e, f = self.transform

        def world(x, y):
            return a * x + b * y + c, d * x + e * y + f

        return self.has_roads_in_world(
            [world(x0, y0), world(x1, y0), world(x1, y1), world(x0, y1)], buffer_m)

    def has_roads_in_world(self, corners, buffer_m: float = 10.0) -> bool:
        return self.tree is not None and len(self.tree.query(Polygon(corners).buffer(buffer_m))) > 0

    def describe(self, edge_ids) -> list[dict]:
        """OSM tags for the mapped edges associated with one detected track."""
        return [{"id": edge_id, **self.edge_tags[edge_id]} for edge_id in edge_ids if edge_id in self.edge_tags]

    def paint_over_vehicles(self, chip, confidence, labels, vehicles, valid, edge_ids,
                            resolution_m: float) -> bool:
        """Fill vehicle occlusions on matched roads when image road pixels continue either side."""
        if not vehicles.any() or not edge_ids:
            return False
        corridor = self._corridor(chip, confidence.shape, edge_ids, resolution_m, radius_m=6.0)
        if not corridor.any():
            return False

        road = confidence > 0
        close_radius = min(48, max(1, round(2.5 / (resolution_m * chip.level))))
        connected = ndi.binary_closing(road, structure=disk(close_radius))
        fill = vehicles & valid & corridor & connected & ~road
        if not fill.any():
            return False
        distances, nearest = ndi.distance_transform_edt(~road, return_indices=True)
        nearest_labels = labels[nearest[0], nearest[1]]
        fill &= (nearest_labels > 0) & (distances <= close_radius * 2)
        labels[fill] = nearest_labels[fill]
        confidence[fill] = confidence[nearest[0][fill], nearest[1][fill]]
        return bool(fill.any())

    def fill_semantic_mask_gaps(self, chip, confidence, vehicles, valid, resolution_m: float) -> bool:
        """Fill a short vehicle occlusion where the road mask and an OSM corridor agree."""
        if not vehicles.any() or self.tree is None:
            return False
        edge_ids = self._nearby_edges(chip, 6.0)
        corridor = self._corridor(chip, confidence.shape, edge_ids, resolution_m, radius_m=6.0)
        if not corridor.any():
            return False

        road = confidence > 0
        close_radius = min(48, max(1, round(2.5 / (resolution_m * chip.level))))
        connected = ndi.binary_closing(road, structure=disk(close_radius))
        fill = vehicles & valid & corridor & connected & ~road
        if not fill.any():
            return False
        distances, nearest = ndi.distance_transform_edt(~road, return_indices=True)
        fill &= distances <= close_radius * 2
        confidence[fill] = confidence[nearest[0][fill], nearest[1][fill]]
        return bool(fill.any())

    def _nearby_edges(self, chip, buffer_m: float) -> list[int]:
        if self.tree is None:
            return []
        x0, y0, x1, y1 = chip.core
        a, b, c, d, e, f = self.transform

        def world(x, y):
            return a * x + b * y + c, d * x + e * y + f

        footprint = Polygon([world(x0, y0), world(x1, y0), world(x1, y1), world(x0, y1)])
        indexes = self.tree.query(footprint.buffer(buffer_m))
        return [self.edge_ids[int(index)] for index in indexes]

    def _corridor(self, chip, shape, edge_ids, resolution_m: float, radius_m: float) -> np.ndarray:
        height, width = shape
        x0, y0 = chip.core[:2]
        x1, y1 = x0 + width * chip.level, y0 + height * chip.level
        a, b, c, d, e, f = self.transform

        def world(x, y):
            return a * x + b * y + c, d * x + e * y + f

        footprint = Polygon([world(x0, y0), world(x1, y0), world(x1, y1), world(x0, y1)])
        inverse_det = a * e - b * d
        centres = np.zeros(shape, dtype=bool)
        for edge_id in edge_ids:
            edge_index = self.edge_indexes.get(edge_id)
            if edge_index is None:
                continue
            clipped = self.lines[edge_index].intersection(footprint)
            for part in getattr(clipped, "geoms", [clipped]):
                if part.geom_type != "LineString" or part.length <= 0:
                    continue
                spacing = max(resolution_m * chip.level * 0.5, 0.1)
                count = max(2, math.ceil(part.length / spacing))
                for fraction in np.linspace(0, 1, count):
                    east, north = part.interpolate(fraction, normalized=True).coords[0]
                    rx = (e * (east - c) - b * (north - f)) / inverse_det
                    ry = (a * (north - f) - d * (east - c)) / inverse_det
                    col = round((rx - x0) / chip.level)
                    row = round((ry - y0) / chip.level)
                    if 0 <= row < height and 0 <= col < width:
                        centres[row, col] = True
        if not centres.any():
            return centres
        distance = ndi.distance_transform_edt(~centres) * resolution_m * chip.level
        return distance <= radius_m
