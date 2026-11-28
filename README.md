# Project Raven – billable quantities from drone flights

Turns drone point clouds of the K158 road site (3 flights) plus the LandXML design surfaces into
billable quantities per flight interval: earthworks, base course, asphalt, areas finished, with
uncertainty, assumption IDs and flags for work outside the design and material above design.

## Linux pod with Pixi

The prepared environment can run the full quantity report and validation locally.

```sh
pixi run python -m raven ingest
pixi run python -m raven run --validate
pixi run python -m pytest -q tests
```

Open `outputs/latest/quantities.xlsx` for interval quantities, review items, finish-tolerance scenarios and 100 m survey squares. Keep the workbook with its run folder so the relative evidence links work. The matching GIS layer is `survey_squares.geojson`. Open `site_report.pdf` for the printable interval maps and quantities. The default `run` includes the interval accuracy checks. Adding `--validate` also runs synthetic injections, method sensitivity and the 1 m grid comparison, and attaches the results to this run.

## Tight road-height inspection

`pixi run python -m raven precision` tests 1 and 2 cm shortfall scenarios and produces a separate two-sided ±2 cm inspection on a half-sized grid. Open `outputs/precision/latest/precision.md` for point-split errors, known centimetre-height injections, repeat-flight checks, inspection rasters and dated orthophoto review sheets. RGB edge weighting is compared against geometry on spatial holdouts. These checks measure repeatability, and the existing quantity report retains its configured threshold.

## Backend handoff

Run `pixi run python -m raven analyze --config config/raven.yaml` for a private, versioned measurement bundle. The printed manifest links the German statement, station and component quantities, geospatial evidence and revision-aware review cases. The CLI and Python API also support applying decisions and exporting historical revisions. [Backend integration guide](docs/backend.md)

## Visible pavement and drainage

With the private review GeoPackage and manifest in `data/labels/pavement/`, run `pixi run python -m raven segment` followed by `pixi run python -m raven.preview`. Open the **Pavement** section in the HTML. The date-specific map shows predicted paved road and paths, and reviewed drainage locations link to crops from each survey. The report includes held-out pavement error sheets and object matching scores. The fresh run's GIS files stay under `outputs/segmentation/`.

## Alternative environment setup
```bash
conda env create -f environment.yml --solver=libmamba     # env "raven" (macOS or Linux)
conda activate raven
# data: gated HF dataset ctrl-rwth/hackathon-2026 -> data/raw/  (see data_explore.md, never commit data)
```

## Run (P1 engine)
```bash
python -m raven ingest        # grid point clouds + rasterise design (cached in data/derived/, ~1 min)
python -m raven run           # quantities -> outputs/run_<timestamp>/ and outputs/latest/ (~40 s)
python -m pytest -q tests     # synthetic checks of the layer model
```
Outputs: `summary.md` (human-readable), `quantities.json` / `.csv` (per item: value, ±, range, billable,
assumptions), `overview.png` (QA map), `rasters/` (state per flight, change per component per interval),
`zones/` (GeoJSON flags: outside design, above design).

## How it works
1. **Common grid** (0.5 m) for every flight; vehicles and tall narrow objects are masked and filled.
2. **Vertical bias** per flight pair, measured on hard stable surfaces outside the work area, is removed.
3. **Layer model** between design subgrade (EP) and asphalt top (OKD) from `config/raven.yaml`.
4. Per cell and interval, height change is split into fill below subgrade, each layer placed,
   excavation (any lowering), and material above design (not billed).
5. Bridges masked; changes outside the design area and added material above design become review zones.

All settings that encode an assumption are in `config/raven.yaml`; the assumptions themselves, their
evidence and open questions are in [`ASSUMPTIONS.md`](ASSUMPTIONS.md). Exploration: `explore/REPORT.md`.
