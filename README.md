# Project Raven

**Drone flights over a road site, turned into a bill the client can check.**

Raven takes two drone surveys of a construction site, works out what was built in between, matches
it to the contract and prepares the interim invoice with the documentation German public clients
expect. Built for the CTRL Construction Robotics Hackathon 2026 (challenge "Eyes in the Sky") on the
example of the K158 road relocation.

**Try it:** <https://project-raven-v1.vercel.app/> opens with example data; nothing to install.

[Why it matters](#why-it-matters) · [How it works](#how-it-works) · [Status](#status) ·
[German billing terms](#german-billing-terms) · [Rules it follows](#regelwerk-the-rules-each-step-follows) ·
[For developers](#for-developers)

## Why it matters

Road works in Germany are paid by measured quantity. For every billing period the contractor has to
prove what was built (the *Aufmaß*, quantity takeoff) and bills it at the unit prices of the
contract. Under VOB/B, the standard contract terms for construction, the client only has to pay an
invoice it can verify (§14, §16): every cubic metre needs a calculation and evidence behind it.
Today that means survey crews on site, spreadsheets, and rounds of questions with the client's site
supervision.

Raven measures from the air and keeps the paper trail:

- **The whole site from two flights.** Quantities come from comparing the previous and the current
  drone survey, road section by road section.
- **Every euro is traceable.** Each amount leads back to a road section, a measuring method, its
  uncertainty and an evidence sheet.
- **Problems are caught before the client sees them.** 15 checks run before anything is billed:
  items that are not in the contract, wrong units, quantities above 110 % of the contract, sections
  counted twice, missing evidence, poorly aligned flights, and more.
- **It fits the software companies already use.** Raven exports the standard GAEB files (X31
  takeoff, X89 invoice) that German billing software imports, plus a PDF for the client and a CSV
  for Excel.
- **It follows the German rules.** Every item is billed by its DIN trade standard (VOB/C), and every
  step names the rule it follows. See [the rules each step follows](#regelwerk-the-rules-each-step-follows).
- **Data stays with the team.** Raven runs in the browser. The GeoTIFFs stay on the team's own GPU
  machine: Raven names them by a fingerprint and sends only that and the contract items.

## How it works

```mermaid
flowchart LR
  F["Drone flights as GeoTIFF<br/>previous + current"] --> P["Processing service on the GPU machine<br/>align · ground · detect · measure<br/>(processing-api/)"]
  P -- "measured quantities" --> R["Raven<br/>15 checks · review per section"]
  C["Contract bill<br/>GAEB X83 / X84 / X86"] --> R
  R --> X31["X31 takeoff"]
  R --> X89["X89 invoice"]
  R --> PDF["PDF documentation"]
  R --> CSV["CSV for Excel"]
```

1. **Import the flights.** Choose the GeoTIFFs of the previous and the current flight: the
   elevation model (*Höhenmodell*) for volumes and layer areas, and the orthophoto (*Orthofoto*) for
   manholes, gullies and kerbs. Both flights need an elevation model; the orthophoto is needed from
   the current flight. The contract bill is loaded from the company's GAEB file.
2. **Measure.** The processing service on the GPU machine aligns the two flights, keeps only the
   ground, detects manholes, gullies and kerbs, compares the surface with the design, and measures
   every contract item per road section. Raven shows each step as the service reports it.
3. **Check.** Raven runs its checks. Sections with critical findings stay out of the bill until
   someone decides; warnings ask for a look.
4. **Review and bill.** The site manager goes through the items, takes sections in or out, and
   exports the files.

In the app this is a start page, the import, the processing view, and the bill with four tabs:

| Tab | What it shows |
| --- | --- |
| **Aufmaß** (quantities) | Per contract item: contract quantity, previous, this period, total to date, share of the contract, uncertainty, amount. Each item opens into its road sections, each one billable or not. |
| **Risks** | Every check finding, with what it means and what to do, linked to the sections it affects |
| **Regelwerk** (standards) | The trade standard of every item with its billing rule, and the rule each step follows |
| **Export** | X31, X89, PDF or CSV; cumulative or this period only; takeoff number and date |

The screens switch between German and English, and between a light and a dark theme.

### What you get

| Output | For whom | What it is |
| --- | --- | --- |
| **X31 Mengenermittlung** (quantity takeoff) | Client's site supervision, billing software | GAEB file with one calculation row (REB 23.003) per road section |
| **X89 Rechnung** (invoice) | Billing software | GAEB file with the priced interim invoice: quantity × contract unit price, net, VAT, gross |
| **Aufmaßdokumentation** (takeoff documentation) | The people who check the bill: site supervision, later auditors | PDF, see [below](#the-pdf-documentation) |
| **CSV** | Your own checks in Excel | Every section with its billing decision |

### The PDF documentation

The GAEB files are for software; the PDF is the same takeoff for people. It is what VOB/B §14(1)
asks for: the quantity calculations and evidence that prove type and extent of the work. A4
landscape, in German or English:

1. **Cover**: parties, period, takeoff number and date, the amount (net, VAT, gross; for cumulative
   billing split into the previous invoice and this period), key figures, contents
2. **Zusammenstellung** (summary by item), grouped like the contract bill, with subtotals
3. **Übersicht nach Stationierung** (sections along the road): every measured section, billed or held back
4. **Mengenermittlung je Position** (takeoff by item): every billed section with quantities, method,
   uncertainty and evidence
5. **Nicht abgerechnete Abschnitte** (not in this bill), each with its reason
6. **Messverfahren und Genauigkeit** (method and accuracy): flights, alignment, coverage, methods,
   the result of every check, evidence to attach
7. **Regelwerk und Abrechnungsregeln** (standards and billing rules)
8. **Feststellung und Unterschriften** (findings and signatures) for contractor and client

Its total equals the X89 invoice to the cent, and its rows are the rows of the X31 file; the tests
check both.

## Status

| Works today | Not yet |
| --- | --- |
| Reading the contract bill (GAEB DA XML 3.2 and 3.3: X83, X84, X86) | Most of the measuring. The processing service counts objects in the orthophotos today; aligning the flights, terrain models, volumes and layer areas are not built yet, and it reports those steps as skipped. Without a connection, Raven simulates the steps over a prepared measurement file. |
| Jobs on the processing service (GPU machine), followed step by step; GeoTIFFs matched by fingerprint, never uploaded | |
| Reading measured quantities (JSON or CSV), 15 checks, review per section | The invoice as an e-invoice (XRechnung), which public clients usually require; Raven's files go with it as supporting documents |
| Exports X31, X89, PDF and CSV; screens and PDF in German and English | Evidence images inside the PDF; for now the sheets it names are attached by hand |
| Billing rules per trade (VOB/C) shown and checked | A first test import of X31 and X89 into the company's billing software |

All example names, prices and quantities are invented.

## German billing terms

Raven uses the German terms of construction billing (*Fachbegriffe*), because those are the words
the client's site supervision checks the bill in. In English the explanation follows in brackets,
e.g. "LV-Menge (contract qty)"; in German the terms stand alone.

| Term | Meaning |
| --- | --- |
| **Aufmaß** | Quantity takeoff: measuring what was built, the basis of every bill |
| **Leistungsverzeichnis (LV)** | The contract bill of quantities: items with quantity and unit price |
| **OZ** (Ordnungszahl) | Item number in the LV, e.g. `01.0030` |
| **LV-Menge** | Contract quantity of an item |
| **Vormenge · Menge Zeitraum · Gesamtmenge** | Quantity at the previous takeoff · this period · total to date |
| **EP · GP** | Einheitspreis (unit price) · Gesamtpreis (line amount) |
| **Abschlagsrechnung** | Interim invoice. Raven bills cumulatively: total to date, less what the previous invoice covered |
| **Mehrmenge** | Quantity above the contract; above 110 % either side can ask for a new price (VOB/B §2(3)) |
| **Nachtrag** | Change order, needed before work that is not in the LV can be billed |
| **Bauüberwachung** | The client's site supervision, who checks the bill |
| **Gemeinsame Feststellung** | Quantities agreed jointly by both sides (VOB/B §14(2)) |
| **VOB/B · VOB/C (ATV)** | Standard contract terms for construction (DIN 1961) · technical terms with one standard per trade (DIN 18299 ff.); section 5 of each says how the work is measured |
| **GAEB DA XML · REB** | The German exchange format for bills, takeoffs and invoices · the rules for billing calculations |

## Regelwerk: the rules each step follows

| Step | Standard | What Raven does |
| --- | --- | --- |
| Contract bill (Vertrags-LV) | GAEB DA XML 3.2 and 3.3 (X83, X84, X86) | Takes item numbers, texts, units, quantities and unit prices as agreed |
| Flights and alignment | DIN 18710 Ingenieurvermessung (engineering survey); accuracy to agree in the contract | Checks offset (2 cm), spread (3 cm) and coverage (95 %); these limits are Raven's |
| Quantity calculation (Mengenermittlung) | VOB/C: ATV DIN 18299 and the trade's ATV, section 5 "Abrechnung"; REB-VB 22.013 for volumes from terrain models | Gives each item its ATV and shows its rule; checks the ATV the processing states, and that counts are whole |
| Match to the contract | VOB/B §2(2), §2(6) | Bills only contract items in their unit; anything else needs a change order (Nachtrag) |
| Checks before billing | VOB/B §2(3), §14(1) | 15 checks; critical findings keep a section out of the bill |
| Interim invoice (Abschlagsrechnung) | VOB/B §16(1) | Cumulative: total quantity × EP, less the value at the previous invoice; each line rounded once |
| Output | GAEB X31 (REB-VB 23.003), X89; VOB/B §14(1), (2) | Takeoff and invoice files, and the PDF with fields for the joint findings |

Trade standards (ATV) Raven knows, assigned from each item's text and its section in the bill:

| ATV | Trade | Billing rule (section 5, summarised) |
| --- | --- | --- |
| DIN 18299 | All construction work | Quantities from the drawings where the work matches them; otherwise measured on site |
| DIN 18300 | Erdarbeiten (earthworks) | Cut measured where the soil was taken, fill as finished where it was placed; small bodies and pipes are not deducted |
| DIN 18306 | Entwässerungskanalarbeiten (drainage) | Manholes and gullies by count, as the bill states |
| DIN 18315, 18316 | Unbound and hydraulically bound layers | Dimensions of the layer as built |
| DIN 18317 | Asphalt layers | Dimensions of the layer as built; openings up to 1 m² (manhole covers, gullies) are not deducted |
| DIN 18318 | Paving and kerbs | Kerbs by their length along the front face |

**Limits** (also shown in the app):

- The ATV texts are sold by DIN Media; the rules above are summarised from public commentary. The
  edition the contract names is what counts.
- The contract's preliminary notes (Vorbemerkungen), the ZTV (e.g. ZTV E-StB, ZTV Asphalt-StB) and
  special terms can set other billing rules, and they take precedence.
- Agree the drone takeoff with the client and make the findings jointly where possible (VOB/B §14(2)).

### Checks before billing

| Check | Severity |
| --- | --- |
| Item not in the contract (needs a change order) | critical, cannot be billed |
| Unit differs from the contract item | critical, cannot be billed |
| Negative quantities, or station ranges that end before they start | critical, cannot be billed |
| A counted item (Stk) with a fraction of a piece | critical, cannot be billed |
| Processing measured by another trade standard (ATV) than the item falls under | warning |
| Processing asked for a check on site | warning, left out of the bill until ticked |
| Uncertainty above 5 % of the quantity | warning |
| Less than at the previous flight | warning |
| Two rows cover the same stretch of road | warning |
| No evidence reference (VOB/B §14) | warning |
| Stated period quantity differs from total minus previous | warning |
| More than 110 % of the contract quantity (VOB/B §2(3)) | warning |
| Above 100 % but within 110 % | note |
| Flights misaligned (offset > 2 cm or spread > 3 cm) | warning |
| Coverage of the design area below 95 % | warning |

---

## For developers

This repository holds **Raven**, the billing front end of Project Raven, in [`frontend/`](frontend/).
It is a static React app. The GPU work runs in the **processing service**,
[`processing-api/`](processing-api/README.md), on the machine with the models and the GeoTIFFs. Raven
calls it over HTTP ([API.md](processing-api/API.md)) and receives one file
([format below](#input-format-for-the-processing-team)).

### Run it

Needs Node.js 20 or later.

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173
npm test           # unit tests
npm run typecheck
npm run build      # static site in frontend/dist
```

The app opens on a start page with the example contract loaded (`frontend/public/example/`).

- **Import GeoTIFFs** walks through a takeoff: choose or drop the GeoTIFFs of the previous and the
  current flight, watch the processing steps, then open the bill. Raven tells the elevation model
  (one band of heights) from the orthophoto (colour) by the file's header; a second file of the
  same kind replaces the first. Only the TIFF tags are read (size, pixel size, area, format,
  compression, coordinate system, software, date from the file name), wherever they sit in the
  file, so files of many GB open instantly. Classic TIFF, BigTIFF and Cloud Optimized GeoTIFF are
  read in either byte order. **Use the K158 example flights** fills in the hackathon flights
  without the files: the orthophoto of 05.11.2026 as the data set describes it, and an elevation
  model per flight as rasterising its point cloud at 20 cm would give it (the data set has none).
- **Load data** opens a **contract bill** (GAEB DA XML 3.x: X86, or X83/X84) or **measured
  quantities** as JSON or CSV, which go straight to the bill.

`dist/` can be served by any static host; the live demo runs on Vercel.

### Stack

React 18 and TypeScript 5.6, built with Vite 6 and tested with Vitest. PDFs are drawn with jsPDF
and jspdf-autotable, which load only when the PDF format is chosen. Quantities are held in
thousandths and money in cents, as integers, so totals never drift.

### Where things are

| Path (in `frontend/src/`) | What it does |
| --- | --- |
| [`App.tsx`](frontend/src/App.tsx) | Views (start, import, processing, bill) and tabs |
| [`components/`](frontend/src/components/) | The screens; `Term.tsx` sets a German term with its English explanation |
| [`lib/gaeb/readBoQ.ts`](frontend/src/lib/gaeb/readBoQ.ts) | Reads the contract bill (GAEB DA XML) |
| [`lib/geotiff.ts`](frontend/src/lib/geotiff.ts) | Reads GeoTIFF headers (TIFF and BigTIFF) |
| [`lib/flights.ts`](frontend/src/lib/flights.ts) | A flight's GeoTIFFs, and the K158 example flights |
| [`lib/measurements.ts`](frontend/src/lib/measurements.ts) | Reads the processing output (JSON or CSV) |
| [`lib/risks.ts`](frontend/src/lib/risks.ts) | The checks before billing |
| [`lib/norms.ts`](frontend/src/lib/norms.ts) | The ATV of each item, and the standards per step |
| [`lib/billing.ts`](frontend/src/lib/billing.ts), [`lib/numbers.ts`](frontend/src/lib/numbers.ts) | What goes into the bill and what it adds up to, in exact integer arithmetic |
| [`lib/gaeb/exports.ts`](frontend/src/lib/gaeb/exports.ts) | X31, X89 and CSV writers |
| [`lib/report.ts`](frontend/src/lib/report.ts), [`lib/pdf/reportPdf.ts`](frontend/src/lib/pdf/reportPdf.ts) | What the PDF contains, and its layout |
| [`lib/pipeline.ts`](frontend/src/lib/pipeline.ts) | The processing steps, their results, and the simulation |
| [`lib/processing/`](frontend/src/lib/processing/) | The processing service: client, fingerprints, job request, following a run, the connection |
| [`i18n.ts`](frontend/src/i18n.ts) | All wording, in German and English |

### Connect the processing service

The service lives in [`processing-api/`](processing-api/README.md) and runs on the GPU machine, next to
the models and the data. Raven does not move any of that work into the browser; the service exposes it:

1. On the GPU machine: `PYTHONPATH=processing-api python -m raven_api --pipeline demo` (no GPU needed) or
   `--pipeline k158 --config …` (object detection with `roadmarks`). It listens on `127.0.0.1:8100`.
2. Forward port 8100 to your computer (VS Code **Ports** tab, or `ssh -L 8100:127.0.0.1:8100 …`).
3. In Raven, **Import GeoTIFFs** → **Processing service** → connect to `http://localhost:8100`. Add the
   server's GeoTIFFs to the flights, or pick your own copies (matched by fingerprint), and start.

On the GPU machine, everything that touches a model is in this repository, in one pixi environment
(`pixi install -e detect`, see [`pixi.toml`](pixi.toml)). Model weights and imagery stay out of git, under `data/`:

| Path | What it does |
| --- | --- |
| [`processing-api/`](processing-api/README.md) | The service Raven calls: job queue, catalog of GeoTIFFs, the `k158` pipeline, `/evidence` |
| [`detection/roadmarks/`](detection/roadmarks/README.md) | The road-marking detector (YOLO11n arrows, 5 cm): tiling inside a road map, scan, de-duplication |
| [`dashboard/`](dashboard/README.md), [`tif-loader/`](tif-loader/README.md) | Map of both surveys with live road segmentation (SAM 3) and the detector running in the background |
| [`scripts/dashboard_detector.sh`](scripts/dashboard_detector.sh) | Starts the dashboard with the detector |

The detector runs once, in the dashboard, on the road the dashboard has segmented. The service's `k158`
pipeline takes its boxes from there (`"source": "dashboard"`,
[config.dashboard.example.json](processing-api/config.dashboard.example.json)), and Raven lists them under
**Detections**:

```bash
pixi run -e detect dashboard-detector --port 8097     # 1. dashboard + detector (needs data/detection/weights/arrows-v2.pt)
pixi run -e detect raven-api --pipeline k158 --config processing-api/config.dashboard.example.json   # 2. the service
```

`VITE_RAVEN_API_URL` sets the address Raven suggests. The service must measure each trade by its ATV
rule (see [Regelwerk](#regelwerk-the-rules-each-step-follows)) and say which one it used in `atv`; each
contract item arrives with its ATV. The service README explains how to add a measurement.

### Input format for the processing team

One row per **contract item** and **road section**. JSON:

```json
{
  "project": { "name": "K158 Verlegung", "number": "24-0698" },
  "flights": { "previous": "2026-01-15", "current": "2026-11-05" },
  "quality": { "alignment_offset_m": 0.012, "alignment_noise_m": 0.018, "coverage_pct": 97.6 },
  "measurements": [
    {
      "id": "m-001",
      "oz": "01.0030",
      "unit": "m3",
      "station_from": 0,
      "station_to": 200,
      "side": "B",
      "qty_previous": 6412.5,
      "qty_cumulative": 7394.9,
      "qty_period": 982.4,
      "uncertainty": 216.3,
      "method": "DGM-Differenz 0,5 m",
      "atv": "DIN 18300",
      "evidence_ref": "K-01",
      "status": "ok",
      "note": ""
    }
  ]
}
```

| Field | Required | Meaning |
| --- | --- | --- |
| `oz` | yes | Item number in the contract bill, e.g. `01.0030` (sections and item joined by dots) |
| `unit` | yes | Unit of the quantity; must match the contract item (`m3`, `m2`, `m`, `Stk`, `t`) |
| `station_from`, `station_to` | yes | Road section along the axis, in metres |
| `qty_cumulative` | yes | Quantity built up to the current flight |
| `qty_previous` | no | Quantity at the previous flight; otherwise `qty_cumulative − qty_period`, or 0 |
| `qty_period` | no | Change since the previous flight; checked against the two above |
| `side` | no | `L`, `R` or `B` (full width, default) |
| `uncertainty` | no | ± in the same unit |
| `method` | no | How the quantity was measured |
| `atv` | no | Trade standard (VOB/C ATV) whose section 5 the row was measured by, e.g. `DIN 18317`; checked against the item's ATV |
| `evidence_ref` | no | Map sheet or image that shows the quantity |
| `status` | no | `ok` (default) or `check` to ask for a check on site before billing |
| `note` | no | Shown with the row |
| `id` | no | Unique row id; generated when missing |

`quality` is optional and feeds the alignment and coverage checks. The same columns work as **CSV**
(comma or semicolon separated; with semicolons, decimal commas are read), plus optional
`flight_from` and `flight_to` columns. See
[`frontend/public/example/K158_Aufmass_Beispiel.csv`](frontend/public/example/K158_Aufmass_Beispiel.csv).

### How the exports were checked

- **X89**: the bill structure validates against the official GAEB X86 schemas (3.3 and 3.2) when
  its namespace and phase are set to X86; the official X89 schema was not available. Every line
  amount equals quantity × unit price, rounded once.
- **X31**: follows the layout that [pyGAEB](https://pypi.org/project/pyGAEB/) 1.21 writes and reads;
  pyGAEB reads every exported file, and the REB rows of each item add up to its quantity. No
  official X31 schema was available.
- **PDF**: the tests build it in both languages and check that its totals equal the X89 invoice, that
  its rows are those of the X31 takeoff, and that every section left out has a reason. Set
  `EXPORT_DIR` when running the tests to keep the generated files and look at them.
- Before relying on the files, import a first X31 and X89 into the company's billing software.
