"""Boxes from the road-marking detector that runs in the background in the dashboard (``raven_dashboard``).

The dashboard (``scripts/dashboard_detector.sh`` on branch ``danny-dashboard-detector``) keeps scanning both
surveys with ``roadmarks`` and holds every box in world coordinates. ``GET /api/marks/export?date=latest|earlier``
gives one survey's boxes with the file name and size of its orthophoto. This module talks to it over loopback
HTTP with the standard library only: no model, no torch, no shared code.

A job's raster is matched to a dashboard survey by file name and size (the dashboard sends no paths). While
the dashboard is still scanning, ``wait`` reports its progress to the job and polls until it is done.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..contract import ApiError

DEFAULT_URL = "http://127.0.0.1:8097"
SURVEYS = ("latest", "earlier")


class DashboardMarks:
    def __init__(self, url: str = DEFAULT_URL, timeout: float = 10.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _get(self, path: str, timeout: float | None = None):
        request = urllib.request.Request(self.url + path, headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise ApiError(502, "dashboard_error", f"the dashboard at {self.url} answered {e.code} for {path}") from None
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise ApiError(502, "dashboard_unreachable",
                           f"the dashboard is not reachable at {self.url} ({e}); start it with "
                           "scripts/dashboard_detector.sh") from None

    def info(self, timeout: float | None = None) -> dict:
        info = self._get("/api/info", timeout)
        if not isinstance(info, dict):
            raise ApiError(502, "dashboard_error", f"{self.url} does not look like the dashboard")
        return info

    def problem(self) -> str | None:
        """Why jobs cannot take boxes from the dashboard right now, or None."""
        try:
            info = self.info(timeout=1.0)
        except ApiError as e:
            return e.message
        if not info.get("marks"):
            return (f"the dashboard at {self.url} runs without the marking detector: start it with "
                    "scripts/dashboard_detector.sh (--marks-weights)")
        return None

    def export(self, survey: str) -> dict | None:
        return self._get(f"/api/marks/export?date={survey}")

    def find(self, raster) -> str:
        """The dashboard survey (latest or earlier) that holds this catalog raster, by file name and size."""
        name, size = raster.path.name, raster.path.stat().st_size
        seen = []
        for survey in SURVEYS:
            out = self.export(survey)
            if out is None:
                continue
            if out.get("file_name") == name and out.get("size_bytes") == size:
                return survey
            seen.append(f"{survey}: {out.get('file_name')}")
        raise ApiError(422, "dashboard_raster_mismatch",
                       f"the dashboard does not scan {name}; it scans " + ("; ".join(seen) or "nothing"),
                       {"file_name": name, "dashboard": seen})

    def wait(self, survey: str, progress, wait_s: float = 1800, poll_s: float = 2.0) -> dict:
        """The survey's export once the dashboard has scanned all of it.

        ``progress(fraction, done, total)`` is called while waiting; it may raise to stop (a cancelled job).
        """
        end = time.monotonic() + wait_s
        while True:
            out = self.export(survey)
            if out is None:
                raise ApiError(502, "dashboard_error", f"the dashboard no longer scans the {survey} survey")
            state = out.get("state")
            if state == "error":
                raise ApiError(502, "dashboard_error", f"the dashboard's detector failed on {out.get('file_name')}: "
                                                       f"{out.get('message')}")
            if state == "waiting":
                raise ApiError(409, "dashboard_no_road",
                               f"the dashboard has no road map for {out.get('file_name')} yet: {out.get('message')}. "
                               "Open the dashboard, select a road model and look along the road, then start again")
            done, total = int(out.get("tiles_done") or 0), int(out.get("tiles_total") or 0)
            if state == "done":
                return out
            progress(done / total if total else 0.0, done, total)
            if time.monotonic() >= end:
                raise ApiError(504, "dashboard_timeout",
                               f"the dashboard had scanned {done} of {total} areas of {out.get('file_name')} after "
                               f"{wait_s:.0f} s; start the job again later")
            time.sleep(poll_s)


def write_geojson(boxes: list[dict], path: Path, crs: str | None) -> None:
    """Evidence file: one polygon per box in world coordinates, with its class and score."""
    features = []
    for b in boxes:
        l, bo, r, t = b["left"], b["bottom"], b["right"], b["top"]
        features.append({"type": "Feature", "properties": {"class": b["cls"], "score": b["score"]},
                         "geometry": {"type": "Polygon",
                                      "coordinates": [[[l, bo], [r, bo], [r, t], [l, t], [l, bo]]]}})
    body = {"type": "FeatureCollection", "features": features}
    if crs:
        body["crs"] = {"type": "name", "properties": {"name": crs}}
    path.with_suffix(".geojson").write_text(json.dumps(body), encoding="utf-8")
