# Raven: any road site, processed by a local backend

**Why:** the pitch (3–5 min, live) must show Raven on any road construction site, not only K158. A contractor brings
the design (LandXML) and 2–3 drone flights; Raven builds the site from those and bills it.

**Decided with the user**
- Frontend imports the files and hands them to a backend; the backend does the heavy work (grid, design surfaces,
  centre line, machines/stockpiles, bill) and serves the result back. Backend runs on the pitch laptop only (data terms).
- Bill per item and per 200 m section has three figures: built so far (measured), final at completion (design vs the
  first flight), remaining (final − built, with % complete).
- Pitch clouds are small (< 100 MB each), so upload to the local backend is quick.

**Approaches considered:** (1) everything in the browser with parallel workers — most new code, ~1 min per run;
(2) local Python backend reusing the trusted pipeline — picked; (3) browser as is + LandXML — 5 min per run, not
stage-safe.

**My calls (builder)**
- Backend: Python stdlib `ThreadingHTTPServer` on 127.0.0.1:8765, no new dependencies. Vite dev server proxies `/api`.
- API:
  - `POST /api/jobs` → `{"id"}`
  - `PUT /api/jobs/<id>/files/<name>` raw body (design .xml and flight .las/.laz)
  - `POST /api/jobs/<id>/run` `{"design": [name...], "flights": [{"name", "date"}...], "project"?: {"name","number"}}`
  - `GET /api/jobs/<id>` → `{"state": "queued|running|done|error", "stage": 0..8, "fraction": 0..1, "error"?: str}`;
    stage indices are the frontend's STAGES (read, align, ground, detect, design, measure, match, check)
  - `GET /api/jobs/<id>/site/<file>` → the site bundle (same format as `public/local-site/`), so the frontend loads it
    with `loadBundleFromUrl`.
  - Live preview: the status also carries `preview_seq` (0 = none yet); `GET /api/jobs/<id>/preview` → the newest
    `{seq, grid: {x0, y0 (north edge), cell, w, h}, z, zRange, dz, outline, axis, ticks, machines, flight}`, z and dz as
    base64 little-endian float32 rows north-first (NaN = no data), at most 400 cells a side, sent at most once a second.
    Heights grow while each flight is read (oldest first); outline + centre line follow the design, then machines
    (blobs of 10 m² or more), cut/fill and the station ticks on surveyed road. The processing screen draws it live.
- Grid: 1 m, the clouds' header bounds intersected with the design's bounds + 150 m (cell size grows if > 25 M cells).
- Design: every TIN `Surface` in the LandXML files. Road top (OKD) / subgrade (EP) picked by name (OKD, Oberkante,
  FB, top, final → road top; EP, Planum, subgrade → subgrade); one surface only → it is the subgrade.
  Rasterised on the given TIN faces (matplotlib `LinearTriInterpolator`).
- Centre line: traced from the road-top surface as today; starts at the north end for a N–S road, west end for an
  E–W road. LandXML alignment later.
- Machines/stockpiles: the existing height-based mask; the image detector needs an orthophoto (later).
- Flights sorted by date: first = starting ground, last = current, second-to-last = previous (= first with 2 flights).
- `measurements.json` rows gain `qty_final` (same rules as the measured quantities, applied to the design surface);
  frontend shows final, remaining and % complete when present.
- Any backend failure → banner + prepared results (existing fallback).
- Contract item numbers: the measured items keep the catalogue numbers 01.0020…02.0040; a new site's contract must
  use them (mapping later).

**Test:** K158's own LandXML and cropped flights through the backend as an unknown site; compare to stored numbers.
