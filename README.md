# Project Raven: billable quantities from drone flights

Turns three drone point clouds of the K158 road site, plus the LandXML design surfaces, into billable
quantities per flight interval. That covers earthworks, base course, asphalt and finished areas, each with
uncertainty, assumption IDs and flags for work outside the design or material above it. The orthophotos add
pavement and surface maps and road-marking detection.

**The data is confidential.** Nothing under `data/` or `outputs/` (or derived from it) is committed or uploaded.

## Start here

| Read | For |
|---|---|
| [`SETUP.md`](SETUP.md) | fresh pod → environments, data download (Hugging Face + sciebo), private backup, rebuild |
| [`Continue_Dev.md`](Continue_Dev.md) | running handoff log: results, open questions, gotchas |
| [`ASSUMPTIONS.md`](ASSUMPTIONS.md) | assumption register; every assumption-bearing setting is in `config/raven.yaml` |
| [`CLAUDE.md`](CLAUDE.md) | commands and architecture, for agents and humans |

## Quick run (Pixi, Linux)

```sh
pixi install                                   # default env; `pixi install -e detect` adds torch/ultralytics (GPU)
pixi run python -m raven ingest                # point clouds + design -> 0.5 m grids in data/derived/ (~1 min)
pixi run python -m raven run --validate        # quantities -> outputs/latest/ (workbook, PDF, GIS, accuracy)
pixi run python -m pytest -q tests             # synthetic tests, no site data needed
```

Open `outputs/latest/quantities.xlsx` and `site_report.pdf`. Keep them inside their run folder so the evidence
links work.

## Components

| Part | Command / folder | Docs |
|---|---|---|
| Quantity engine (height vs design, layer cake, intervals) | `raven ingest`, `raven run`, `raven validate` | `CLAUDE.md`, `ASSUMPTIONS.md` |
| ±2 cm road-height inspection | `raven precision` | `Continue_Dev.md` §10 |
| Backend bundle, review decisions, revisions | `raven analyze`, `review-apply`, `export` | [`docs/backend.md`](docs/backend.md) |
| November pavement mask + drainage review | `raven segment` (needs `data/labels/pavement/`) | `Continue_Dev.md` §14 |
| Native-resolution surfaces | `raven segment-native`, `surface-score` | `docs/backend.md` |
| Zero-shot surface material × height (work in progress) | `pixi run -e detect python -m raven fuse` | `CLAUDE.md` |
| Offline HTML walkthrough | `python -m raven.preview` | `Continue_Dev.md` §12 |
| **Road-marking detector** (portable plugin) | [`detection/`](detection/README.md) | [`detection/roadmarks/README.md`](detection/roadmarks/README.md) |
| Annotator helpers (candidates ↔ TIFF annotator) | `scripts/object_review_list.py`, `scripts/import_model_boxes.py` | `Continue_Dev.md` §18 |
| 2D-change experiment labeller | `python -m raven.experiment.labeler` | `Continue_Dev.md` §18 |

## How the engine works

1. Every flight goes on one common 0.5 m grid. Vehicles and tall narrow objects are masked and filled.
2. Vertical bias per flight pair, measured on hard stable ground outside the work area, is removed.
3. The layer model runs between design subgrade (EP) and asphalt top (OKD), as set in `config/raven.yaml`.
4. Per cell and interval, height change is split into fill below subgrade, each layer placed, excavation (any
   lowering), and material above design (not billed).
5. Bridges are masked. Change outside the design area and material above it become review zones.

Exploration findings from the first day are in [`explore/REPORT.md`](explore/REPORT.md). The plan and pitch
outline are in [`roadmap.md`](roadmap.md). On macOS, `environment.yml` (conda) is an alternative to Pixi.
