"""roadmarks: detect road markings (and other small objects) on an orthophoto inside a road map.

Plugin entry point::

    from roadmarks import Roi, OrthoTiler, YoloDetector, scan
    roi = Roi.from_file("road_mask.tif", crs="EPSG:25832", buffer_m=1.5)
    with OrthoTiler("ortho.tif", roi, scale=2, tile=640, overlap=128) as tiler:
        boxes = scan(tiler, YoloDetector("best.pt", conf=0.25))   # boxes in native ortho pixels
"""
from .boxes import Box, load_annotator, suppress
from .detector import Detector, YoloDetector, scan
from .geo import OrthoTiler, Roi, Tile

__all__ = ["Box", "Detector", "OrthoTiler", "Roi", "Tile", "YoloDetector", "load_annotator", "scan", "suppress"]
