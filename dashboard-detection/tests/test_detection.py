"""The method contract and the background analyzer: two synthetic surveys on different grids, stand-in models."""
import numpy as np
import pytest
from conftest import BOTH, E0, EARLY_ONLY, N0, SIDE, WORLD, RedSquares, analyzer_for, centres, wait_done

from dashboard_detection.__main__ import ARROWS_WEIGHTS, parse_weights, register_detectors
from dashboard_detection.object_detection.analyzer import Analyzer, Survey
from dashboard_detection.object_detection.detector import YoloModel
from dashboard_detection.object_detection.harness import (Detections, check_model, detect_checked, input_spec,
                                                          normalize_result)


# ---------------------------------------------------------------- contract
def test_results_may_be_arrays_or_detections_and_are_clipped_to_the_tile():
    rows = normalize_result(np.array([[-5, 10, 30, 700, 0.5, 1], [4, 4, 4, 9, 0.9, 0]]), classes=2, side=640)
    assert rows.tolist() == [[0, 10, 30, 640, 0.5, 1]]                  # clipped; the empty box removed
    same = normalize_result(Detections(np.array([[1, 2, 3, 4]]), np.array([0.7]), np.array([0])), 1, 640)
    assert same.tolist() == [[1, 2, 3, 4, 0.7, 0]]
    assert normalize_result(np.zeros((0, 6)), 1, 640).shape == normalize_result([], 1, 640).shape == (0, 6)


@pytest.mark.parametrize("bad", [
    np.zeros((1, 5)), [[0, 0, 5, 5, 1.5, 0]], [[0, 0, 5, 5, 0.5, 1]], [[0, 0, 5, 5, 0.5, 0.5]],
    [[5, 0, 0, 5, 0.5, 0]], [[0, 0, np.nan, 5, 0.5, 0]],
    Detections(np.zeros((2, 4)), np.zeros(1), np.zeros(2))])
def test_outputs_that_break_the_contract_are_refused(bad):
    with pytest.raises(ValueError):
        normalize_result(bad, classes=1, side=640)


def test_check_model_runs_a_method_on_one_tile_of_its_size():
    model = RedSquares(tile=320, overlap=64)
    assert check_model(model).shape == (0, 6) and model.sizes == {(320, 320, 3)}
    image = np.zeros((320, 320, 3), np.uint8)
    image[10:50, 20:60, 0] = 255
    assert check_model(model, image)[:, :4].tolist() == [[20, 10, 60, 50]]
    assert check_model(model, image, floor=0.95).shape == (0, 6)        # scores below the floor are dropped
    with pytest.raises(TypeError):
        check_model(object())
    with pytest.raises(ValueError, match="overlap"):
        input_spec(RedSquares(tile=64, overlap=64))

    class Short(RedSquares):
        def detect(self, images, floor):
            return []
    model = Short()
    model.load()
    with pytest.raises(ValueError, match="0 results for 1"):
        detect_checked(model, [image], 0.25)


# ---------------------------------------------------------------- registry
def test_registered_methods_have_menu_text_and_weight_files():
    detectors = register_detectors()
    assert next(iter(detectors)) == "arrows-v2"
    for key, model in detectors.items():
        assert model.display_name and model.description and model.image_handling in ("local", "remote")
        input_spec(model)
    assert detectors["arrows-v2"].weights == ARROWS_WEIGHTS                          # from the dataset
    other = register_detectors(parse_weights(["arrows-v2=/somewhere/other.pt"]))
    assert str(other["arrows-v2"].weights) == "/somewhere/other.pt"
    with pytest.raises(ValueError, match="unknown detection method: nope"):
        register_detectors({"nope": "x.pt"})
    with pytest.raises(ValueError, match="ID=FILE"):
        parse_weights(["best.pt"])


# ---------------------------------------------------------------- analyzer
def test_every_object_is_found_once_on_each_survey_in_world_coordinates(surveys):
    analyzer = analyzer_for(surveys).start()
    try:
        results = wait_done(analyzer)
    finally:
        analyzer.stop()
    for key, expected in (("latest", BOTH), ("earlier", BOTH + EARLY_ONLY)):
        r = results[key]
        assert r["state"] == "done" and r["tiles_done"] == r["tiles_total"] > 1
        assert r["counts"] == {"Arrows": len(expected)}                  # the square on a tile edge counts once
        for (e, n), (fe, fn) in zip(sorted(expected), centres(r)):
            assert abs(e - fe) < 0.1 and abs(n - fn) < 0.1
        for b in r["boxes"]:
            assert abs(b["right"] - b["left"] - SIDE) < 0.15


def test_counts_in_view_and_score_filter(surveys):
    analyzer = analyzer_for(surveys).start()
    try:
        wait_done(analyzer)
        near_first = (E0 + 20, N0 - 15, E0 + 30, N0 - 5)                  # only the first square
        r = analyzer.request(near_first, "earlier")
        assert r["counts_in_view"] == {"Arrows": 1} and r["counts"] == {"Arrows": 3} and r["view_done"]
        assert len(r["boxes"]) == 1
        r = analyzer.request(near_first, "earlier", min_score=0.95)
        assert r["counts"] == {} and r["boxes"] == []
    finally:
        analyzer.stop()


def test_each_method_reads_each_raster_at_its_own_resolution(surveys):
    analyzer = analyzer_for(surveys, {"fine": RedSquares(), "coarse": RedSquares(gsd=0.125, tile=320, overlap=64)})
    for model in analyzer.detectors:
        analyzer._load(model)
    assert analyzer.scans["fine"]["latest"].scale == pytest.approx(2.0)            # 0.05 m / 0.025 m
    assert analyzer.scans["fine"]["earlier"].scale == pytest.approx(0.05 / 0.03)
    assert analyzer.scans["coarse"]["latest"].scale == pytest.approx(5.0)
    assert analyzer.scans["fine"]["latest"].tiles[0].size == 640 * 2               # raster pixels per tile side
    assert analyzer.scans["coarse"]["latest"].tiles[0].size == 320 * 5
    assert len(analyzer._rois) == 1                                                # one road map, read once
    analyzer.stop()


def test_only_the_selected_method_runs_and_each_keeps_its_results(surveys):
    first, second = RedSquares("Arrows"), RedSquares("Gully", score=0.6)
    analyzer = analyzer_for(surveys, {"first": first, "second": second}).start()
    try:
        wait_done(analyzer, "first")
        assert second.loads == 0                                         # not asked for: not loaded
        other = wait_done(analyzer, "second")
        back = wait_done(analyzer, "first")
    finally:
        analyzer.stop()
    assert other["latest"]["detector"] == "second" and other["latest"]["counts"] == {"Gully": 2}
    assert back["latest"]["counts"] == {"Arrows": 2} and back["latest"]["classes"] == ["Arrows"]
    assert first.loads == second.loads == 1
    with pytest.raises(KeyError):
        analyzer.request(WORLD, model="third")


def test_tiles_under_the_view_are_scanned_first(surveys):
    analyzer = analyzer_for(surveys)
    analyzer._load("red")
    scan = analyzer.scans["red"]["latest"]
    far_corner = (E0 + 55, N0 - 50, E0 + 75, N0 - 30)
    for i in scan.next_chunk(2, far_corner):
        x0, y0, x1, y1 = scan.bounds[i]
        assert x0 < far_corner[2] and x1 > far_corner[0] and y0 < far_corner[3] and y1 > far_corner[1]
    assert not scan.view_done(far_corner)
    analyzer.stop()


def test_missing_weights_fail_that_method_only(surveys):
    detectors = {"yolo": YoloModel("/nonexistent/best.pt", display_name="YOLO"), "red": RedSquares()}
    analyzer = analyzer_for(surveys, detectors).start()
    try:
        r = wait_done(analyzer)["latest"]
        assert r["state"] == "error" and "weights not found" in r["model"]["message"]
        assert wait_done(analyzer, "red")["latest"]["counts"] == {"Arrows": 2}
    finally:
        analyzer.stop()


def test_a_method_that_breaks_the_contract_is_reported(surveys):
    class Wrong(RedSquares):
        def detect(self, images, floor):
            return [np.array([[0, 0, 5, 5, 7.0, 0]]) for _ in images]
    analyzer = analyzer_for(surveys, {"wrong": Wrong()}).start()
    try:
        r = wait_done(analyzer)["latest"]
        assert r["state"] == "error" and "detection failed" in r["message"] and r["boxes"] == []
    finally:
        analyzer.stop()


def test_a_survey_without_a_road_map_fails_alone(surveys):
    latest, earlier, road = surveys
    analyzer = Analyzer({"latest": Survey(latest, road, latest.name), "earlier": Survey(earlier, None, earlier.name)},
                        {"red": RedSquares()}).start()
    try:
        r = wait_done(analyzer)
        assert r["earlier"]["state"] == "error" and "road map" in r["earlier"]["message"]
        assert r["latest"]["state"] == "done" and r["latest"]["counts"] == {"Arrows": 2}
    finally:
        analyzer.stop()


def test_openai_arrow_condition_survives_scan_and_pixel_conversion(surveys, monkeypatch, tmp_path):
    import json
    from io import StringIO

    from affine import Affine
    from dashboard_detection.object_detection import openai_vision
    from dashboard_detection.server import boxes_in_pixels

    def respond(request, *, timeout):
        body = json.loads(request.data)
        assert body["store"] is False
        assert body["input"][0]["content"][1]["image_url"].startswith("data:image/jpeg;base64,")
        output = {"arrows": [{"x0": 250, "y0": 250, "x1": 350, "y1": 350,
                              "score": 0.9, "condition": "faded"}]}
        return StringIO(json.dumps({"status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(output)}]},
        ]}))

    monkeypatch.setenv("OPENAI_API_KEY", "test-token")
    monkeypatch.setattr(openai_vision, "urlopen", respond)
    analyzer = analyzer_for(surveys, {"openai": openai_vision.OpenAIVisionArrows(cache_dir=tmp_path)}).start()
    try:
        result = wait_done(analyzer)["latest"]
    finally:
        analyzer.stop()
    assert result["state"] == "done"
    assert result["classes"] == ["Arrows"]
    assert result["counts"] == {"Arrows": len(result["boxes"])}
    boxes = boxes_in_pixels(result, Affine(0.05, 0, E0, 0, -0.05, N0))["boxes"]
    assert boxes[0]["condition"] == "faded"
    assert boxes[0]["x1"] - boxes[0]["x0"] == pytest.approx(64)


def test_openai_cache_reuses_empty_results_and_invalidates_changed_requests(tmp_path, monkeypatch):
    from dashboard_detection.object_detection.openai_vision import OpenAIVisionArrows

    image = np.full((64, 64, 3), 120, np.uint8)
    calls = []

    def respond(self, body):
        calls.append(body)
        return []

    monkeypatch.setattr(OpenAIVisionArrows, "_request", respond)
    monkeypatch.setenv("OPENAI_API_KEY", "test-token")
    first = OpenAIVisionArrows(cache_dir=tmp_path)
    first.load()
    assert first.detect([image], 0.25)[0].shape == (0, 6)
    assert len(calls) == 1
    cache_file, = tmp_path.glob("*/*.json")

    restarted = OpenAIVisionArrows(cache_dir=tmp_path)
    restarted.api_key = None
    restarted.detect([image], 0.8)
    assert len(calls) == 1

    with pytest.raises(RuntimeError, match="uncached tile"):
        restarted.detect([255 - image], 0.25)
    other_model = OpenAIVisionArrows("other-model", cache_dir=tmp_path)
    other_model.api_key = None
    with pytest.raises(RuntimeError, match="uncached tile"):
        other_model.detect([image], 0.25)

    cache_file.write_text("{")
    first.detect([image], 0.25)
    assert len(calls) == 2
    restarted.detect([image], 0.25)
    assert len(calls) == 2
