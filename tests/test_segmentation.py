import numpy as np
import rasterio
from rasterio.transform import from_origin

from raven.segmentation import descriptors, segment
from raven.segmentation_review import match, scores


def test_object_assignment_is_one_to_one_and_respects_radius():
    # Nearest-pair greedy would consume the only reference reachable by the second proposal.
    proposals = [[0.1, 0], [-0.6, 0], [8, 8]]
    reference = [[0, 0], [0.7, 0]]
    assert match(proposals, reference) == (2, 1, 0)
    assert match([], reference) == (0, 0, 2)
    assert scores(0, 1, 0)["recall"] is None


def test_tiled_pavement_keeps_georeferencing_nodata_and_texture_at_seams(tmp_path):
    rng = np.random.default_rng(65)
    image = rng.integers(0, 255, size=(4, 48, 560), dtype=np.uint8)
    image[3] = 255
    image[3, :, 275:290] = 0

    class TextureThreshold:
        def predict(self, features):
            return features[:, -1] > 42

    import cv2
    features, valid = descriptors(image)
    expected = np.full(valid.shape, 255, dtype=np.uint8)
    expected[valid] = TextureThreshold().predict(features[valid])
    interior = cv2.erode(valid.astype("uint8"), np.ones((3, 3), np.uint8)) != 0
    expected[interior] = cv2.medianBlur(expected, 3)[interior]
    transform = from_origin(100, 200, .25, .25)
    path = tmp_path / "source.tif"
    with rasterio.open(path, "w", driver="GTiff", width=560, height=48, count=4, crs="EPSG:25832",
                       transform=transform, dtype="uint8") as src:
        src.write(image)
    with rasterio.open(path) as src:
        segment(src, TextureThreshold(), tmp_path / "mask.tif")
    with rasterio.open(tmp_path / "mask.tif") as mask:
        assert mask.nodata == 255 and mask.transform == transform
        assert mask.crs.to_epsg() == 25832
        np.testing.assert_array_equal(mask.read(1), expected)
