# Adding a segmentation method

The dashboard treats image segmentation as a provider behind one shared interface. The map,
chip scheduling, cache, confidence display, OSM filtering, and area comparison do not depend on a
provider's implementation.

## Provider contract

The provider boundary is intentionally small. Each method implements:

```python
class RoadModel(Protocol):
    def load(self) -> str: ...
    def segment(self, rgb: np.ndarray, floor: float) -> RoadSegmentation | np.ndarray: ...
```

`load()` initializes credentials, weights, or a remote client and returns a short status string.
The analyzer loads each registered method once, on demand. `segment()` receives one **1008 × 1008
RGB `uint8` chip** and a score floor from 0 to 1. It returns a `RoadSegmentation` or a
confidence-only `uint8` array. The shared output type lives in `road_tracking/harness.py`; model
implementations do not need to inherit from a base class.

`RoadSegmentation` contains:

- `confidence`: `uint8`, same height and width as the input, values 0–100.
- `instances`: `uint8` label image of the same shape. Use one label for a semantic mask if the
  method does not provide separate instances.
- `occlusions`: optional boolean image of the same shape. True pixels are excluded from the road
  mask, for example detected vehicles. The OSM guide can use these pixels to fill a short gap when
  road pixels connect on both sides.

Confidence values are percentages (`0` to `100`), with zero meaning background. Outputs are
validated by `normalize_result`. A provider returning polygons can use
`PolygonRoadModel` and implement `propose(rgb, floor)` instead; the base class rasterizes its
polygon-and-score results into the same contract.

Providers may be called by the map worker and area calculator. Keep `segment()` safe for concurrent
calls, or protect model state with a provider-level lock. Keep credentials and network handling
inside the provider. Set `image_handling = "remote"` when input imagery leaves this machine; the UI
reports that from provider metadata.

## Register a method

1. Implement the provider in `road_tracking/` and give it `display_name`, `description`, and
   `image_handling` attributes. `image_handling` is `"local"` or `"remote"`.
2. Import it in `raven_dashboard/__main__.py` and add one entry to `register_segmenters()` using a
   lowercase ID such as `"my-method"`. IDs may contain lowercase letters, digits, and hyphens;
   `graph` is reserved for the precomputed road-graph view.
3. Run `check_model(provider, rgb)` on a representative 1008 × 1008 chip during development. It
   loads the provider and checks the output contract.

The `/api/info` method list, browser selector, and area-calculation choices are built from this
registry. The API accepts registered IDs dynamically, so adding a provider does not require a
method-specific server or UI branch. The first registry entry is the default unless
`Analyzer(default_model=...)` is set. Method IDs are also used to isolate cache entries and tracks.

## Shared dashboard behavior

All providers use `grid.ANALYSIS_LEVEL` (10 cm/px for the K158 imagery), regardless of map zoom.
The viewport determines which image chips are requested. Up to 64 visible chips are scheduled in a
batch, and completed results are cached by method and chip. No adjacent chips are scheduled ahead.
The dashboard always loads an OSM graph, and every inference provider is restricted to visible chips
within its 10 m centerline buffer. The graph display is a separate non-inference option.

**Measure area** needs nothing from a provider beyond the map's cached masks: `outline.py` follows the
road from the clicked side through neighbouring chips up to the cuts, and returns a simplified polygon
or the chips still without a mask (`/api/area/outline`).

The cut-based area comparison uses the selected inference method on both surveys at the same
analysis level. It takes the connected road-mask section on the clicked side of the cuts and uses
the mask edge for its sides; only shared image coverage inside that section is counted. Selecting
the precomputed graph view disables that calculation.

## Existing examples

- `Sam3Road`: local text-prompted mask and optional vehicle occlusion output.
- `OpenAIVisionRoad`: remote polygon proposals, converted to the common mask contract.
- `PolygonRoadModel`: base adapter for any provider that returns polygon proposals.
