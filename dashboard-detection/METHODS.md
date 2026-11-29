# Adding a detection method

The dashboard treats object detection as a provider behind one shared interface. The map, road-map tiling,
scheduling, de-duplication, caching, counts and survey comparison do not depend on a provider's implementation.

## Provider contract

Each method implements:

```python
class DetectionModel(Protocol):
    classes: Sequence[str]

    def load(self) -> str: ...
    def detect(self, images: list[np.ndarray], floor: float) -> Sequence[Detections | np.ndarray]: ...
```

`load()` initializes credentials, weights, or a remote client, fills `classes` and returns a short status string.
The analyzer loads each registered method once, when it is first selected; raise `RuntimeError` with a message the
viewer can act on. `detect()` receives a batch of **RGB `uint8` tiles**, everything outside the road map black, and
a score floor from 0 to 1. It returns one result per tile, either:

- an `(N, 6)` array of `[x0, y0, x1, y1, score, class index]`, or
- a `Detections(boxes, scores, labels)` from `object_detection/harness.py`.

Boxes are in tile pixels, scores from 0 to 1, and class indices point into `classes`. Outputs are validated by
`normalize_result`; boxes are clipped to the tile and scores below the floor are dropped. Providers need not
inherit from a base class.

## Input size

Optional attributes say how the orthophoto is cut for a method:

| Attribute | Default | Meaning |
|---|---|---|
| `gsd` | `0.05` | metres per input pixel; each raster is resampled to it, whatever its own pixel size |
| `tile` | `640` | side of the square tile, in input pixels |
| `overlap` | `128` | overlap of neighbouring tiles; **must exceed the largest object**, because boxes cut by a tile edge are dropped |

At the defaults the overlap is 6.4 m. A method can set `roi_buffer_m` to override the dashboard's road-map
buffer and `batch_size` to limit how many tiles it receives at a time.

For per-box paint condition, a method can expose `class_conditions` parallel to `classes`. Multiple indices can
share the same class name so boxes with different conditions still count and merge as the same class.

## Register a method

1. Implement the provider in `object_detection/` and give it `display_name`, `description`, and `image_handling`
   attributes. `image_handling` is `"local"` or `"remote"`; the page tells the viewer when imagery leaves the
   machine.
2. Import it in `dashboard_detection/__main__.py` and add one entry to `register_detectors()` using a lowercase ID
   such as `"gully-yolo"`. IDs may contain lowercase letters, digits, and hyphens.
3. Run `check_model(provider, tile)` on a representative tile during development. It loads the provider and checks
   the output contract.

For another set of YOLO weights, step 1 is already done:

```python
"gully-yolo": YoloModel(file("gully-yolo"), display_name="Gullies · YOLO11n, 5 cm", gsd=0.05,
                        description="Road gullies."),
```

Put its weights in `data/detection/weights/gully-yolo.pt`, or pass `--weights gully-yolo=FILE`.

The `/api/info` method list and the browser selector are built from this registry. The API accepts registered IDs,
so adding a method needs no server or page change. The first registry entry is the default.

## Shared dashboard behavior

Only the method selected last runs. It works through the road map of each survey, the tiles in view first, until
the map is done. Each method keeps its own boxes and progress, so switching back resumes where it stopped. Boxes
of overlapping tiles are merged per class.

## Existing examples

- `YoloModel`: local Ultralytics YOLO weights, built on `roadmarks.YoloDetector`.
- `RedSquares` in `tests/conftest.py`: the smallest complete method.
