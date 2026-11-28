"""Reader-facing results for the opt-in fine-grid height inspection."""


def number(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def render(result):
    settings = result["settings"]
    band = 100*settings["inspection_band_m"]
    scale = result["resolution_m"]
    method_names = {"parent":"Parent cell mean","raw":"Fine cell mean","centred":"Design-slope centring",
                    "local":"Height-guided neighbours","image":"Height and RGB-guided neighbours"}
    lines = ["# Road height precision test", "",
        f"This inspection measures how closely disjoint point samples agree, "
        f"how often earlier road surfaces repeat across flights, and how much observed road falls within ±{band:g} cm of design. "
        f"The inspection grid is {scale:g} m. Its design footprint is {result['inspected_design_m2']:,.1f} m².", "",
        "## Point-sample holdout", "",
        "Points in each flight were randomly split into two disjoint halves. Each estimator used the first half to predict "
        "the mean elevation of the second at its actual sampling position. The parent-cell prediction uses the first half of the original grid. "
        "Fine-cell centring accounts for the design slope and the offset of the points from the cell centre. "
        "Height-guided smoothing averages neighbouring design residuals. The image variant additionally downweights visible colour changes.", "",
        "The shared production object and interpolation mask is derived from the full cloud. The split evaluates estimation on that retained footprint. "
        f"All methods were scored on the same directly observed cells within 15 cm of design in the first half, with at least "
        f"{settings['min_points_per_half']} points in each half. Every qualifying {settings['holdout_block_m']:g} m square has one vote "
        f"in the mean absolute error (MAE). The experiment reserves one in three squares for testing, excludes a one-cell border and "
        f"requires {settings['min_block_area_m2']:g} m² per square. Estimator selection uses development squares and a "
        f"{settings['adoption_gain_cm']:g} cm minimum improvement. The remaining squares evaluate that choice.", "",
        "| Flight | Estimator | Development MAE (cm) | Held-out MAE (cm) | Held-out 90th absolute error (cm, cells) | Test blocks | Test area (m²) |",
        "|---|---|---:|---:|---:|---:|---:|"]
    date, latest = list(result["flights"].items())[-1]
    test = latest["scores"]["holdout"]
    parent, selected = test["parent"], test[latest["chosen"]]
    headline = [f"**{date}.** Held-out point-sample MAE went from {number(parent['block_mae_cm'],3)} cm "
                f"on the parent grid to {number(selected['block_mae_cm'],3)} cm with {method_names[latest['chosen']].lower()} "
                f"across {selected['blocks']} spatial squares. The replicated ±{band:g} cm inspection marks "
                f"{latest['classes_m2']['within']:,.1f} m² within band.", ""]
    if latest["ortho_review"]:
        headline += [f"[Review the orthophoto alongside the height classes]({latest['ortho_review']}).", ""]
    lines[2:2] = headline
    for date,flight in result["flights"].items():
        for method,metrics in flight["scores"]["holdout"].items():
            name = method_names[method] + (" **(selected)**" if flight["chosen"]==method else "")
            develop = flight["scores"]["development"][method]["block_mae_cm"]
            lines.append(f"| {date} | {name} | {number(develop,3)} | {number(metrics['block_mae_cm'],3)} | "
                         f"{number(metrics['p90_abs_cm'],3)} | {metrics['blocks']} | {metrics['cells']*scale**2:,.1f} |")
    lines += ["", "### Improvement over the parent grid", "",
              "| Flight | Held-out blocks | MAE reduction (cm) | 95% paired block bootstrap interval (cm) |",
              "|---|---:|---:|---:|"]
    for date,f in result["flights"].items():
        gain = f["parent_gain"]
        if gain:
            low, high = gain["interval_cm"]
            lines.append(f"| {date} | {gain['blocks']} | {gain['mean_cm']:+.3f} | {low:+.3f} to {high:+.3f} |")
    lines += ["", "## What the orthophoto adds", "",
        "Only an image from the corresponding survey may guide its estimator. RGB contrast identifies image edges, including markings, "
        "shadows and material boundaries. All elevations come from the point cloud. The comparison below uses the same cells and "
        "height weights with and without the RGB weights. Positive gain means a smaller height prediction error using RGB.", "",
        "| Flight | Held-out subset | Blocks | MAE gain (cm) | 95% paired block bootstrap interval (cm) |",
        "|---|---|---:|---:|---:|"]
    for date,flight in result["flights"].items():
        for key, label in (("holdout_photo","Valid image"),("holdout_edges","High-contrast image edges")):
            gain = flight["image_gain"].get(key)
            if gain:
                low,high=gain["interval_cm"]
                lines.append(f"| {date} | {label} | {gain['blocks']} | {gain['mean_cm']:+.4f} | {low:+.4f} to {high:+.4f} |")
    for date,f in result["flights"].items():
        if f["ortho_review"]:
            lines += ["", f"[Orthophoto and classification review sheets for {date}]({f['ortho_review']}). "
                      "Windows are ranked by the area of split disagreement in view and drawn from distinct spatial blocks."]
    lines += ["", "## Centimetre-scale injections", "",
        f"One {settings['injection_size_m']:g} m square per eligible held-out block was selected by coverage, using first-half height proximity "
        "and point counts. A known vertical step was then applied only to second-half points inside each square. The estimator was "
        "recomputed including its neighbours. Each site's result is the median difference from the independent first-half estimate. "
        "The zero step measures the rate of spurious patch changes in the first partition. Signed injections test both raising and lowering, including their edges.", "",
        "| Flight | Injected step (cm) | Sites | Median recovered (cm) | 90th absolute patch error (cm) | Patches measuring outside ±2 cm (%) |",
        "|---|---:|---:|---:|---:|---:|"]
    for date,f in result["flights"].items():
        for s in f["injections"]:
            lines.append(f"| {date} | {s['true_cm']:+g} | {s['sites']} | {number(s['median_recovered_cm'],3)} | "
                         f"{number(s['p90_abs_error_cm'],3)} | {number(s['outside_2cm_pct'],1)} |")
    lines += ["", "## Two-sided inspection against the design", "",
        f"Each eligible cell is checked against the design surface at −{band:g} and +{band:g} cm using both point halves and the pooled estimate. "
        "The random split is repeated with a second seed and the same selected estimator. A map cell gets a directional result only when "
        "both halves of both partitions and the pooled estimate agree. These two partitions reuse the survey observations. "
        "Missing support, interpolated cells and excluded objects "
        "within the inspected footprint count as insufficient. Bridges and cells outside the fine design footprint are outside the inspection. "
        "The absolute design comparison uses each flight in its supplied datum.", "",
        "| Flight | Within (m²) | Below (m²) | Above (m²) | Split disagreement (m²) | Insufficient (m²) | Map |",
        "|---|---:|---:|---:|---:|---:|---|"]
    for date, f in result["flights"].items():
        a=f["classes_m2"]
        lines.append(f"| {date} | " + " | ".join(number(a[k],1) for k in
                     ("within","below","above","disagreement","insufficient")) + f" | [GeoTIFF]({f['raster']}) |")
    lines += ["", "Map classes are 1 within, 2 below, 3 above, 4 disagreement, 5 insufficient, and 255 outside. "
        "Agreement between point halves can persist even if the whole flight has a vertical offset.", "",
        "### Repeat partition", "",
        "The second partition uses the same held-out spatial blocks, predictor and scoring rules. Different counts per half can "
        "change the eligible area. Only consensus cells enter the within-band map class.", "",
        "| Flight | First split within (m²) | Second split within (m²) | Consensus (m²) | Second split held-out MAE, parent → selected (cm) |",
        "|---|---:|---:|---:|---:|"]
    for date,f in result["flights"].items():
        s = f["repeat"]
        lines.append(f"| {date} | {number(s['primary_within_m2'],1)} | {number(s['repeat_within_m2'],1)} | "
                     f"{number(s['consensus_within_m2'],1)} | {number(s['parent_holdout']['block_mae_cm'],3)} → {number(s['holdout']['block_mae_cm'],3)} |")
    lines += ["", "### Sensitivity to a shared vertical shift", "",
        "These areas use the pooled estimate on the eligible footprint. The shifts are diagnostic scenarios.", "",
        "| Flight | Assumed shift (cm) | Pooled area within the two-sided band (m²) |", "|---|---:|---:|"]
    for date,f in result["flights"].items():
        for s in f["datum_stress"]:
            lines.append(f"| {date} | {s['shift_cm']:+g} | {number(s['pooled_within_m2'],1)} |")
    lines += ["", "## Newly finished road by interval", "",
        "This uses the production definition of finished road, with a variable maximum shortfall and the configured upper above-design limit. "
        "The exterior bias correction applies to the later flight. The two common-footprint columns compare estimators on identical fine cells. "
        "The final column includes the production pipeline's full footprint and allowable interpolations.", "",
        "| Interval | Shortfall (cm) | Comparable area (m²) | Fine newly finished (m²) | Parent, same footprint (m²) | Production, full footprint (m²) |",
        "|---|---:|---:|---:|---:|---:|"]
    for key, iv in result["intervals"].items():
        for s in iv["scenarios"]:
            lines.append(f"| {key} | {s['shortfall_cm']:g} | {number(iv['common_area_m2'],1)} | {number(s['fine_m2'],1)} | "
                         f"{number(s['parent_same_support_m2'],1)} | {number(s['production_full_m2'],1)} |")
    lines += ["", "## Cross-flight repeatability", "",
        "The earlier flight defines the finished-road cohort. Both flights must have hard directly observed surfaces. "
        "The prior-grade subset also requires earlier pavement within 15 cm of the preceding survey after its pair correction. "
        "Selection uses no later design-height or change cutoff. Results cover the held-out block interiors with adequate area. "
        "Real resurfacing or settlement can contribute to these differences.", "",
        "| Interval | Earlier cohort | Blocks | Area (m²) | Median change (cm) | 90th absolute block-median change (cm) | Cells within 2 cm of earlier height (%) |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for key,iv in result["intervals"].items():
        for name,s in iv["controls"].items():
            lines.append(f"| {key} | {name.replace('_',' ')} | {s['blocks']} | {number(s['area_m2'],1)} | "
                         f"{number(s['median_cm'])} | {number(s['block_median_abs_p90_cm'])} | {number(s['within_2cm_pct'],1)} |")
    lines += ["", "### Exterior reference holdout", "",
        "The exterior median bias was estimated on development blocks only, using the usual hard-surface and maximum-change training filters. "
        "Held-out exterior cells were screened for direct smooth, low-slope observations in both flights and received no change cutoff. "
        "These surfaces can also include seasonal or real changes.", "",
        "| Interval | Development bias (cm) | Test blocks | Test area (m²) | Median residual (cm) | 90th absolute block-median change (cm) |",
        "|---|---:|---:|---:|---:|---:|"]
    for key,iv in result["intervals"].items():
        e = iv["exterior"]
        if e["holdout"]:
            s=e["holdout"]
            lines.append(f"| {key} | {number(e['bias_cm'])} | {s['blocks']} | {number(s['area_m2'],1)} | "
                         f"{number(s['median_cm'])} | {number(s['block_median_abs_p90_cm'])} |")
    lines += ["", "Independent surveyed heights on permanent in-work-area marks are still needed to establish absolute centimetre accuracy. "
        "The point halves share photogrammetry, registration and design errors. The RGB image shares the November survey geometry. "
        "The production quantities continue to use the configured billing threshold.", "",
        "[Machine-readable results](precision.json) · [Interval scenarios](finish_scenarios.csv)", ""]
    return "\n".join(lines)
