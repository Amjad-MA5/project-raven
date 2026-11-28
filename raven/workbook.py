"""Local quantity workbook for site review, generated from the same records as the CSV."""
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from raven.evidence import survey_squares
from raven.engine.quantities import earthwork_activity


def write_workbook(report: dict, out: Path) -> None:
    wb = Workbook()
    summary = wb.active
    summary.title = "Site progress"

    def table(sheet, headers, widths):
        sheet.append(headers)
        for cell, width in zip(sheet[1], widths):
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="24475A")
            sheet.column_dimensions[cell.column_letter].width = width
        sheet.freeze_panes = "A2"
        sheet.sheet_view.showGridLines = False
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.orientation = "landscape"
        sheet.page_setup.fitToWidth = 1

    def link(cell, path):
        cell.hyperlink = path
        cell.style = "Hyperlink"

    table(summary, ["Flight", "Finished road (%)", "Road area (m²)", "Fill remaining (m³)", "Evidence"],
          [22, 23, 22, 25, 32])
    for date, status in report["flights"].items():
        summary.append([date, status["road_finished_pct"], status["road_area_m2"],
                        status["remaining"]["earthworks_to_subgrade_m3"], "Surface classification"])
        link(summary.cell(summary.max_row, 5), f"rasters/state_{date}.tif")

    notes = [report["project"], "Site quantity review", "Quantities are measured for consecutive survey intervals.",
             "Use the unit required by the contract. Area, volume and mass can describe the same work.",
             "Check the assumed pavement build-up, density, finished surface and scope against the bill of quantities.",
             "Volume uncertainty covers vertical measurement. Scenario ranges show sensitivity to specific assumptions.",
             "Survey squares use the southwest corner in the project CRS. Contract stationing and reference quantities await confirmation."]
    settings = report["run"]["config"]
    for band in settings["layers"]["stack"]:
        thickness = band["thickness"]
        basis = "remaining depth to design subgrade" if thickness == "rest" else f"{100*thickness:g} cm"
        density = band.get("density_t_m3")
        if density is not None:
            basis += f", density {density:g} t/m³"
        notes.append(f"{band['name'].replace('_', ' ').capitalize()} model — {basis}")
    notes.append(f"Shoulder/topsoil band — {100*settings['sides']['topsoil_thickness']:g} cm above subgrade.")
    for note in notes:
        summary.append([note])
        summary.merge_cells(start_row=summary.max_row, start_column=1, end_row=summary.max_row, end_column=5)
    for label, file in [("Printable interval maps and quantities", "site_report.pdf"), ("Quantity report and assumptions", "summary.md"), ("Spatial overview", "overview.png")]:
        summary.append([label])
        link(summary.cell(summary.max_row, 1), file)

    earth = wb.create_sheet("Earthworks by phase")
    table(earth, ["From survey", "To survey", "Fill placed (m³)", "Excavation (m³)", "Cut + fill activity (m³)",
                  "Of cut, below subgrade (m³)", "Of cut, above subgrade (m³)"], [20, 20, 23, 23, 28, 32, 32])
    activity = report.get("earthwork_activity") or earthwork_activity(report)
    columns = ("fill_m3", "cut_m3", "gross_activity_m3", "cut_below_subgrade_m3", "cut_above_subgrade_m3")
    for phase in activity["phases"]:
        earth.append([phase["start"], phase["end"], *(phase[key] for key in columns)])
    last_phase_row = earth.max_row
    earth.append(["All measured phases", None, *(activity["totals"][key] for key in columns)])
    for cell in earth[earth.max_row]:
        cell.font = Font(bold=True, color="18394A")
    for note in ("In-place work inside the design footprint. Excavation above subgrade may include old pavement.",
                 "Cut and fill are separate operations. Material excavated and placed elsewhere contributes to both.",
                 "Work reversed between flights can be invisible. Haulage requires independent records."):
        earth.append([note])
        earth.merge_cells(start_row=earth.max_row, start_column=1, end_row=earth.max_row, end_column=7)

    bill = wb.create_sheet("Measured work")
    review = wb.create_sheet("Review and breakdowns")
    for sheet in (bill, review):
        table(sheet, ["Interval", "Item", "Quantity", "Unit", "Vertical ±", "Scenario low", "Scenario high",
                      "Assumptions", "Basis", "Evidence"], [29, 54, 15, 10, 15, 15, 15, 32, 77, 36])
    accuracy = wb.create_sheet("Accuracy")
    table(accuracy, ["Interval", "Block (m)", "Reference blocks", "Block sigma (cm)", "Block source",
                     "Common sigma (cm)", "Road check area (m²)", "Median road change (cm)", "Road NMAD (cm)"],
          [29, 14, 19, 21, 19, 23, 24, 26, 20])
    tolerance = wb.create_sheet("Finish scenarios")
    table(tolerance, ["Interval", "Shortfall below design (cm)", "Newly finished road (m²)"], [29, 30, 29])
    for interval, iv in report["intervals"].items():
        a, b = interval.split("->")
        suffix = f"_{a}_{b}.tif"
        sources = {"Earthworks fill (below design subgrade)": "change_earthworks",
                   "Earthworks cut – total": "cut_billable_depth",
                   "Disappeared tall-object footprint": "disappeared_tall_objects",
                   "Lowering beneath disappeared tall objects": "cut_pending_review",
                   "Road area finished to design surface": "newly_finished_road",
                   "Material placed ABOVE design surface": "change_above_design",
                   "Topsoil / shoulder material placed (sides)": "change_topsoil"}
        for layer in report["design"]["layers"]:
            label = layer["name"].replace("_", " ").capitalize() + " placed"
            for item in (label, label + " (mass)"):
                sources[item] = "change_" + layer["name"]
        for line in iv["items"]:
            sheet = bill if line["billable"] else review
            lo, hi = line["range"] or (None, None)
            name = line["item"]
            note = line["note"]
            if line["unit"] == "m2" and line["range"]:
                note = "Range varies the later surface height by the configured residual shift."
            path = "overview.png"
            if name in sources:
                path = "rasters/" + sources[name] + suffix
            elif name.startswith("Change OUTSIDE"):
                path = f"zones/outside_design_{a}_{b}.geojson"
            sheet.append([interval.replace("->", " → "), name.strip(), line["value"], line["unit"],
                          line["uncertainty"], lo, hi, ", ".join(line["assumptions"]), note, Path(path).name])
            link(sheet.cell(sheet.max_row, 10), path)
            sheet.cell(sheet.max_row, 9).alignment = Alignment(wrap_text=True)
        u = iv["bias"]["volume_uncertainty"]
        road = iv["finished_road_check"]
        accuracy.append([interval, u["block_size_m"], u["n_reference_blocks"], 100*u["block_sigma_m"],
                         "Fallback" if u["block_fallback"] else "Reference blocks", 100*u["common_sigma_m"],
                         road["area_m2"], road["median_cm"], road["nmad_cm"]])
        for scenario in iv["finished_sensitivity"]:
            tolerance.append([interval, 100*scenario["shortfall_m"], scenario["newly_finished_m2"]])
    fields, spatial_rows = survey_squares(report, out)
    squares = wb.create_sheet("Survey squares")
    field_labels = [name.replace("_m3", " (m³)").replace("_m2", " (m²)").replace("_", " ").capitalize()
                    for name in fields]
    table(squares, ["Interval", "SW easting (m)", "SW northing (m)", *field_labels],
          [29, 21, 21] + [22] * len(fields))
    for row in spatial_rows:
        squares.append(row)
    summary.append([f"100 m survey squares, southwest corner in {report['grid']['crs']}"])
    link(summary.cell(summary.max_row, 1), "survey_squares.geojson")
    if "validation" in report:
        validation = report["validation"]
        injection = wb.create_sheet("Injection checks")
        table(injection, ["Injected object", "Sites", "Expected (m³)", "Recovered median (m³)", "5th pct (m³)",
                          "95th pct (m³)"], [30, 12, 22, 26, 20, 20])
        for name, result in validation["injection"].items():
            injection.append([name, result["sites"], result["true_m3"] * result["expected_fraction"],
                              result["recovered_median_m3"], *result["recovered_p05_p95_m3"]])
        summary.append(["Full validation and sensitivity"])
        link(summary.cell(summary.max_row, 1), validation["report"])
    for sheet in wb.worksheets[1:]:
        sheet.auto_filter.ref = sheet.dimensions
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                if cell.data_type == "n" and cell.value is not None:
                    cell.number_format = '#,##0.##'
    earth.auto_filter.ref = f"A1:G{last_phase_row}"
    wb.save(out / "quantities.xlsx")
