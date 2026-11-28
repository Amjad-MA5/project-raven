# Project Raven – billable quantities from drone flights

Turns drone point clouds of the K158 road site (3 flights) plus the LandXML design surfaces into
billable quantities per flight interval: earthworks, base course, asphalt, areas finished, with
uncertainty, assumption IDs and flags for work outside the design and material above design.

## Setup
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
