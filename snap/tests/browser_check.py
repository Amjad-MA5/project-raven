"""Real-browser check of the web app: headless Chromium (WebGL through SwiftShader, or the GPU if the machine has the NVIDIA GL libraries), against a RUNNING server.

   pixi run browser-install                        # once per machine (apt + Chromium download)
   pixi run python tests/browser_check.py --url http://127.0.0.1:8081 [--tile N] [--shots DIR] [--out docs/browser_results.json]

It loads the page, waits for the app to start, reports the WebGL renderer, loads a tile, right-clicks the highest voxel (live preview), presses E (Segment Everything) and runs a text
search, and fails on any page error, console error or failed request. Screenshots go to --shots (default ./browser_out, git-ignored): they show partner data, keep them out of the repo.
The jsdom suite (tests/test_ui.py) tests the page logic with stubbed canvases; this is the only test that draws with real WebGL."""
import argparse, json, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8081"); ap.add_argument("--tile", type=int, help="tile number to load (default: the middle one of the list)")
ap.add_argument("--shots", default="browser_out"); ap.add_argument("--out", default="browser_results.json"); ap.add_argument("--timeout", type=float, default=90.0)
ap.add_argument("--gpu", action="store_true", help="do not force SwiftShader (use when the NVIDIA GL libraries are set up, see the compute notes)")
a = ap.parse_args()
from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout

res, info = {}, {}
def check(name, ok, detail=""):
    res[name] = dict(ok=bool(ok), detail=str(detail)); print(("PASS " if ok else "FAIL ") + name, detail, flush=True)
shots = Path(a.shots); shots.mkdir(parents=True, exist_ok=True)
msgs, errors, failed = [], [], []

BLANK_JS = """() => { const g = document.getElementById('gl'); const c = document.createElement('canvas'); c.width = g.width; c.height = g.height;
  const x = c.getContext('2d'); x.drawImage(g, 0, 0); const d = x.getImageData(0, 0, c.width, c.height).data; const seen = new Set(); let nonwhite = 0, n = 0;
  for (let i = 0; i < d.length; i += 4 * 97) { n++; if (d[i] < 250 || d[i+1] < 250 || d[i+2] < 250) nonwhite++; seen.add((d[i] >> 4) * 256 + (d[i+1] >> 4) * 16 + (d[i+2] >> 4)); }
  return { nonwhite_pct: Math.round(1000 * nonwhite / n) / 10, distinct_colours: seen.size, width: g.width, height: g.height }; }"""

with sync_playwright() as p:
    args = ["--no-sandbox", "--ignore-gpu-blocklist", "--enable-webgl"] + ([] if a.gpu else ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--use-gl=angle"])
    br = p.chromium.launch(headless=True, args=args)
    page = br.new_page(viewport={"width": 1500, "height": 900})
    page.on("console", lambda m: msgs.append((m.type, m.text)))
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("requestfailed", lambda r: failed.append(f"{r.url} {r.failure}"))
    page.on("response", lambda r: failed.append(f"{r.status} {r.url}") if r.status >= 400 and not r.url.endswith("favicon.ico") else None)
    t0 = time.time()
    page.goto(a.url, wait_until="domcontentloaded", timeout=30000)
    try:
        page.wait_for_function("window.__snap && window.__snap.ready", timeout=30000); started = True
    except PWTimeout:
        started = False
    info["start_s"] = round(time.time() - t0, 2)
    page.screenshot(path=str(shots / "01_start.png"))
    consoletxt = page.evaluate("document.getElementById('console').textContent")
    check("the app starts in the browser (window.__snap.ready)", started, f"{info['start_s']} s; console panel: {consoletxt.strip()[:160]!r}; page errors: {errors[:2]}")
    if not started:
        print("--- browser console ---"); [print(" ", t, m) for t, m in msgs[:20]]
        json.dump(dict(checks=res, info=info, console=msgs, errors=errors, failed=failed), open(a.out, "w"), indent=1); br.close(); sys.exit(1)

    hint0 = page.evaluate("(() => { const h = document.getElementById('hint'), l = document.getElementById('loading'); return { hint_visible: !!h && !h.hidden, starting_note_hidden: !l || l.hidden }; })()")
    check("before a tile is loaded the empty view says what to do and the 'Starting...' note is gone", hint0["hint_visible"] and hint0["starting_note_hidden"], hint0)
    info["webgl"] = page.evaluate("""() => { const c = document.createElement('canvas'); const g = c.getContext('webgl'); if (!g) return null; const e = g.getExtension('WEBGL_debug_renderer_info');
        return { renderer: e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : g.getParameter(g.RENDERER), version: g.getParameter(g.VERSION), max_point_size: g.getParameter(g.ALIASED_POINT_SIZE_RANGE)[1] }; }""")
    check("WebGL is available", info["webgl"] is not None, info["webgl"])
    st = page.evaluate("({tiles: __snap.state.tiles.length, engine: __snap.state.info.engine, banner: !document.getElementById('banner').hidden})")
    check("tile list and density map arrived", st["tiles"] > 0, st)

    tile = a.tile if a.tile is not None else page.evaluate("__snap.state.tiles[Math.floor(__snap.state.tiles.length / 2)].n")
    t0 = time.time()
    page.evaluate("(n) => { const t = __snap.state.tiles.find((x) => x.n === n); __snap.actions.selectTile(t); __snap.actions.loadTile(); }", tile)
    try:
        page.wait_for_function("__snap.state.n > 0 && __snap.state.busy === 0", timeout=a.timeout * 1000); loaded = True
    except PWTimeout:
        loaded = False
    info["load_tile_s"] = round(time.time() - t0, 1); info["tile"] = tile
    page.wait_for_timeout(1500)
    page.screenshot(path=str(shots / "02_loaded.png"))
    nvox = page.evaluate("__snap.state.n"); b = page.evaluate(BLANK_JS)
    check("a tile loads and is drawn (the canvas is not blank)", loaded and nvox > 1000 and b["nonwhite_pct"] > 5 and b["distinct_colours"] > 20, f"tile {tile}: {nvox:,} voxels in {info['load_tile_s']} s; canvas {b}")
    info["canvas_after_load"] = b
    fit = page.evaluate("""() => { const S = __snap.state, r = document.getElementById('gl').getBoundingClientRect(); let inside = 0;
        for (let i = 0; i < S.n; i++) { const q = __snap.project(S.xyz[i*3], S.xyz[i*3+1], S.xyz[i*3+2]); if (q.w > 0 && q.x >= 0 && q.y >= 0 && q.x <= r.width && q.y <= r.height) inside++; }
        return { voxels_on_screen_pct: Math.round(1000 * inside / S.n) / 10, hint_hidden: (() => { const h = document.getElementById('hint'); return !h || h.hidden; })() }; }""")
    check("the tile fits in the view when it loads (at least 98% of its voxels on screen) and the hint is gone", fit["voxels_on_screen_pct"] >= 98 and fit["hint_hidden"], fit)

    # right-click on the highest voxel
    pos = page.evaluate("""() => { const S = __snap.state; let top = 0; for (let i = 1; i < S.n; i++) if (S.xyz[i*3+2] > S.xyz[top*3+2]) top = i;
        const q = __snap.project(S.xyz[top*3], S.xyz[top*3+1], S.xyz[top*3+2]); const r = document.getElementById('gl').getBoundingClientRect(); return { x: r.left + q.x, y: r.top + q.y, top, inside: q.x > 0 && q.y > 0 && q.x < r.width && q.y < r.height }; }""")
    page.mouse.click(pos["x"], pos["y"], button="right")
    try:
        page.wait_for_function("__snap.state.preview.length === 1", timeout=20000); prev = True
    except PWTimeout:
        prev = False
    page.wait_for_timeout(800); page.screenshot(path=str(shots / "03_click.png"))
    pv = page.evaluate("(__snap.state.preview[0] ? {label: __snap.state.preview[0].label, iou: __snap.state.preview[0].iou, n: __snap.state.preview[0].n, hud: document.getElementById('hud-click').textContent} : null)")
    check("a right-click gives a live preview mask", prev and pv and pv["n"] > 0, f"click at ({pos['x']:.0f}, {pos['y']:.0f}) on the highest voxel, in view: {pos['inside']}; {pv}")

    page.keyboard.press("n"); page.keyboard.press("f")
    try:
        page.wait_for_function("__snap.state.objects.length >= 1", timeout=20000); fin = True
    except PWTimeout:
        fin = False
    check("N then F finalizes the click into an object in the list", fin and page.evaluate("document.querySelectorAll('#objects li').length") >= 1)

    t0 = time.time(); page.keyboard.press("e")
    try:
        page.wait_for_function("__snap.state.cacheReady === true", timeout=a.timeout * 1000); ev = True
    except PWTimeout:
        ev = False
    info["everything_s"] = round(time.time() - t0, 1); page.wait_for_timeout(800); page.screenshot(path=str(shots / "04_everything.png"))
    objs = page.evaluate("__snap.state.objects.map((o) => o.label + ':' + o.n)")
    check("E runs Segment Everything and lists masks (or says it found none)", ev or "Could not generate" in page.evaluate("document.getElementById('console').textContent"), f"{info['everything_s']} s; {objs[:8]}")

    page.fill("#text-prompt", "building"); page.press("#text-prompt", "Enter")
    try:
        page.wait_for_function("__snap.state.highlight !== null", timeout=30000); hl = True
    except PWTimeout:
        hl = False
    page.wait_for_timeout(500); page.screenshot(path=str(shots / "05_text.png"))
    if ev and objs:
        check("text search highlights a mask", hl, page.evaluate("document.getElementById('console').textContent").strip().splitlines()[-1][:160])

    # orbit with the mouse and zoom: the renderer must keep drawing
    box = page.evaluate("(() => { const r = document.getElementById('gl').getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()")
    page.mouse.move(box["x"], box["y"]); page.mouse.down(); page.mouse.move(box["x"] + 120, box["y"] + 60, steps=8); page.mouse.up(); page.mouse.wheel(0, -300); page.wait_for_timeout(600)
    b2 = page.evaluate(BLANK_JS); page.screenshot(path=str(shots / "06_orbit.png"))
    check("orbit and zoom keep drawing", b2["nonwhite_pct"] > 2 and b2["distinct_colours"] > 10, b2)

    errs_console = [m for t, m in msgs if t == "error"]
    check("no page errors, console errors or failed requests during the whole run", not errors and not errs_console and not failed, f"page errors {errors[:2]}, console errors {errs_console[:2]}, failed {failed[:3]}")
    final_console = page.evaluate("document.getElementById('console').textContent")
    check("no ERROR line in the app's console panel", "ERROR" not in final_console, final_console.strip().splitlines()[-1][:160] if final_console.strip() else "")
    br.close()

json.dump(dict(checks=res, info=info, browser_console=msgs[:40]), open(a.out, "w"), indent=1)
print(f"\n{sum(v['ok'] for v in res.values())}/{len(res)} checks passed"); sys.exit(0 if all(v["ok"] for v in res.values()) else 1)
