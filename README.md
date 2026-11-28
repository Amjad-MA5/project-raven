# Project Raven

Drone flights over the K158 road site turned into quantities a site manager can bill
(CTRL Construction Robotics Hackathon 2026, challenge "Eyes in the Sky").

This repository holds **Raven**, the billing front end of Project Raven, in [`frontend/`](frontend/). It reads
the contract bill of quantities and the quantities the processing pipeline measured, shows the
risks in them, and exports the bill as GAEB files. The processing itself (point clouds, models)
is built separately and hands over one file, described below.

## Run the front end

Needs Node.js 20 or later.

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173
npm test         # unit tests
npm run build    # static site in frontend/dist
```

The app opens on a start page with the example contract loaded (`frontend/public/example/`).

- **Import point clouds** walks through a takeoff the way a site manager would do it: choose the
  previous and the current flight (LAS or LAZ), watch the processing steps, then open the bill.
  Only the file headers are read (point count, area, software, coordinate system, date from the
  file name), so 1 GB files open instantly. **Use the K158 example flights** fills in the two
  hackathon flights without the files.
- **Load data** opens the **contract bill** (GAEB DA XML 3.x: X86, or X83/X84) or **measured
  quantities** as JSON or CSV (format below), which go straight to the bill.

Everything runs in the browser; no file leaves the computer. The header switches between light,
dark and the system theme, and between German and English; both choices are remembered.

### Processing is simulated for now

The processing (aligning the flights, ground filtering, the detection model, measuring per
section) is built separately. Until it is connected, the app plays its eight steps with fixed
durations and labels them as a demo; the results shown come from the loaded measurement file, so
the numbers during processing match the bill. To connect the real service, replace
`simulateProcessing` in [`frontend/src/lib/pipeline.ts`](frontend/src/lib/pipeline.ts) with a call
that uploads the flights, reports each step's progress through the same callback and returns the
service's measurement file in the format below.

## What it does

- **Quantities**: per contract item, the contract quantity, the quantity at the previous flight,
  this period, total to date, share of the contract, uncertainty and the amount for the period.
  Each item opens into its road sections, where every section can be taken in or out of the bill.
- **Risks**: checks run on every load. Critical ones keep a section out of the bill by default.

  | Check | Severity |
  | --- | --- |
  | Item number not in the contract (needs a change order) | critical |
  | Unit differs from the contract item | critical |
  | Negative quantities or station ranges that end before they start | critical |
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

- **Export** of the sections in the bill:

  | Format | Use |
  | --- | --- |
  | GAEB **X31** Mengenermittlung | Quantity takeoff with one REB 23.003 row per road section |
  | GAEB **X89** Rechnung | Priced bill for an interim invoice: quantity × contract unit price, net, VAT, gross |
  | **PDF** documentation | The takeoff as a document for the client's review (see below) |
  | CSV | Every section with its billing decision, for Excel (semicolons, decimal commas) |

  GAEB versions 3.3 (2021) and 3.2 (2013); quantities either as total to date or for the period only.

### PDF documentation (Aufmaßdokumentation)

VOB/B §14(1) requires an invoice to be verifiable, with the quantity calculations and other
documents that prove type and extent of the work; for interim invoices §16(1) asks for a verifiable
statement too. The GAEB files serve the billing software; the PDF is the same takeoff for the
people who check it (the client's site supervision, later the auditors). It is A4 landscape, in the
language chosen in the header, and has:

1. **Cover**: parties, period between the flights, takeoff number and date, the amount (net, VAT,
   gross, and for cumulative billing the part up to the previous flight and this period), key
   figures and contents.
2. **Summary by item**, grouped by the sections of the contract bill, with subtotals. The total
   equals the X89 net amount on the same basis.
3. **Sections along the road**: every measured section at its station, billed or held back.
4. **Quantity takeoff by item**: every billed section with station, side, quantities, ±, method,
   evidence and note, the same rows as the X31 file; each item adds up to its line in the summary.
5. **Not in this bill**: sections held back, with the reason (the risk that kept them out, or the
   reviewer's decision).
6. **Method and accuracy**: flights, alignment, coverage, uncertainty, measuring methods, the result
   of every check, the evidence sheets to attach, and the source files.
7. **Signatures** for the contractor and the client, with "accepted as stated / with changes".

The writer ([`frontend/src/lib/pdf/reportPdf.ts`](frontend/src/lib/pdf/reportPdf.ts), using jsPDF)
loads only when the PDF format is chosen. What goes into the document is worked out separately in
[`frontend/src/lib/report.ts`](frontend/src/lib/report.ts) and tested against the X31 and X89 output.
Set `EXPORT_DIR` when running the tests to keep the generated PDFs.

### How the GAEB exports were checked

- **X89**: the bill structure validates against the official GAEB X86 schemas (3.3 and 3.2) when
  its namespace and phase are set to X86. The official X89 schema was not available. Every line
  amount equals quantity × unit price, rounded once.
- **X31**: follows the layout that [pyGAEB](https://pypi.org/project/pyGAEB/) 1.21 writes and reads;
  pyGAEB reads every exported file, and the REB rows of each item add up to its quantity. No
  official X31 schema was available.
- Before relying on the files, import a first X31 and X89 into the company's billing software.

## Input format for the processing team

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
| `evidence_ref` | no | Map sheet or image that shows the quantity |
| `status` | no | `ok` (default) or `check` to ask for a check on site before billing |
| `note` | no | Shown with the row |
| `id` | no | Unique row id; generated when missing |

`quality` is optional and feeds the alignment and coverage checks. The same columns work as **CSV**
(comma or semicolon separated; with semicolons, decimal commas are read), plus optional
`flight_from` and `flight_to` columns. See `frontend/public/example/K158_Aufmass_Beispiel.csv`.

All example names, prices and quantities are invented.
