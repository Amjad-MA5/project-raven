"""Exercise the public backend contract using independently invented surveys."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
from openpyxl import load_workbook
import pandas as pd
import pytest
from shapely.geometry import box, mapping

from examples.backend_example import make_inputs
from raven.backend import _apply, analyze, export, review_apply
from raven.backend_evidence import reviewed_parts


def read(path):
    return json.loads(path.read_text())


def test_backend_handoff_and_revision_history(tmp_path):
    config = make_inputs(tmp_path / "example")
    current = analyze(config)
    root = current.parent
    initial = read(current)
    assert initial["stages"]["segmentation"] == "unavailable"
    assert set(initial["imagery"].values()) == {"cloud_rgb"}
    assert all((root / name).is_file() for name in initial["artifacts"].values())
    assert (root / initial["artifacts"]["endpoint"]).is_file()
    cases = read(root / initial["artifacts"]["cases"])
    case = next(c for c in cases if c["kind"] == "component" and c["amounts"].get("P1/fill",0)>0)
    assert all((root / day["image"]).is_file() for day in case["surveys"].values())
    x,y,X,Y = case["bounds"]
    # Deliberately cut through cell interiors; splitting by pixel centre would give the wrong fractions.
    mid = x + (X-x)*.41
    parts = [dict(label="carriageway",geometry=mapping(box(x,y,mid,Y))),
             dict(label="ongoing_construction",geometry=mapping(box(mid,y,X,Y)))]
    batch = dict(run_id=root.name,expected_revision=initial["revision"],request_id="split-one",
                 decisions=[dict(case_id=case["case_id"],action="split",parts=parts)])
    preview = review_apply(root,batch,dry_run=True)
    assert preview["changes"] and read(current)["revision"] == initial["revision"]
    bad = json.loads(json.dumps(batch))
    bad["decisions"][0]["parts"][0]["geometry"] = mapping(box(x,y,mid+.2,Y))
    with pytest.raises(ValueError,match="overlap"):
        review_apply(root,bad)
    assert read(current)["revision"] == initial["revision"]
    with ThreadPoolExecutor(2) as pool:
        paths = list(pool.map(lambda _:review_apply(root,batch),range(2)))
    assert paths[0] == paths[1]
    revised = read(paths[0])
    assert read(current) == revised
    with pytest.raises(ValueError,match="different content"):
        review_apply(root,{**batch,"decisions":[]})
    with pytest.raises(ValueError,match="Stale"):
        review_apply(root,{**batch,"request_id":"stale"})
    if case["amounts"].get("P1/fill"):
        frame = pd.read_csv(root/revised["artifacts"]["components_csv"])
        rows = frame[(frame.period_id=="P1") & (frame.item_id=="fill")].set_index("component_id")
        assert abs(rows.loc["carriageway","amount"] - .41*case["amounts"]["P1/fill"]) < 1e-6
        assert rows.loc["ongoing_construction","amount"] == pytest.approx(.59*case["amounts"]["P1/fill"])
    reviewed = next(c for c in read(root/revised["artifacts"]["cases"]) if c["case_id"] == case["case_id"])
    assert (root/reviewed["review_overlay"]).is_file() and reviewed["review_overlay"] != reviewed["overlay"]
    geom = gpd.read_file(root/revised["artifacts"]["review"],layer="review_regions")
    assert len(geom[geom.case_id==case["case_id"]]) == 2
    workbook = load_workbook(root/revised["artifacts"]["workbook"], read_only=True)
    lines = list(workbook["LV-Übersicht"].values)
    lv = pd.read_csv(root/revised["artifacts"]["lv_csv"])
    assert lv.iloc[0].periode_1 == pytest.approx(lines[1][lines[0].index("periode_1")])
    workbook.close()
    gis = gpd.read_file(root/revised["artifacts"]["review"],layer="allocations")
    csv = pd.read_csv(root/revised["artifacts"]["allocations_csv"])
    np.testing.assert_allclose(csv.amount,gis.amount)
    # Re-exporting requires neither inputs nor the ingest cache.
    (config.parent.parent/"invented").rename(tmp_path/"offline-inputs")
    archived = read(export(root,initial["revision"]))
    assert (root/initial["artifacts"]["allocations_csv"]).read_bytes() == (root/archived["artifacts"]["allocations_csv"]).read_bytes()
    assert read(current)["revision"] == revised["revision"]
    restored = read(review_apply(root,dict(run_id=root.name,expected_revision=revised["revision"],
                                          request_id="undo-one",restore_revision=initial["revision"])))
    assert (root/initial["artifacts"]["allocations_csv"]).read_bytes() == (root/restored["artifacts"]["allocations_csv"]).read_bytes()
    assert review_apply(root,batch) == paths[0]


def test_dated_patchwork_and_disputed_outline():
    old_case = {"kind":"object", "allowed":["manhole","absent","unknown"],
                "surveys":{"earlier":{"image":"a.png"},"later":{"image":"b.png"}},
                "component_survey":"later", "geometry":mapping(box(0,0,1,1))}
    decision = _apply(old_case, {"action":"confirm","survey":"later","label":"patchwork"},
                      {"observations":{"earlier":"absent"}})
    assert decision["observations"] == {"earlier":"absent","later":"patchwork"}
    assert reviewed_parts(dict(old_case,decision=decision))[0]["label"] == "patchwork"
    case = {**old_case,"kind":"component"}
    dispute = _apply(case, {"action":"segmentation_review","reason":"Outline is inaccurate"}, {})
    assert "label" not in dispute
    assert reviewed_parts(dict(case,decision=dispute)) == [
        {"label":"segmentation_review","geometry":case["geometry"]}]
