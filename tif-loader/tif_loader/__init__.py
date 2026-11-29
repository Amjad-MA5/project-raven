"""Windowed access to large GeoTIFFs."""

__version__ = "0.1.0"

from .batch import TifBatch
from .source import TifSource

__all__ = ["TifBatch", "TifSource", "__version__"]
