#!/usr/bin/env python3
"""Headless-Chromium check of viz/webapp/index.html. Needs `playwright` + Chromium (kept in a separate venv, not the project venv), plus pillow and numpy.

  /root/browser-venv/bin/python tests/browser_check.py --real http://127.0.0.1:8091 --id <dataset-id> \
        --multi http://127.0.0.1:8092 --multi-store /tmp/vizstore-smoke --extra-laz /tmp/Synth_Ok.laz --shots ./shots

Exit code 0 only if every check passed. WebGL runs on SwiftShader (software), so this proves the page and data work, not GPU speed.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--no-sandbox"]
STATS = """() => { const v = window.viewer; if (!v) return {viewer: false};
  const pcs = v.scene.pointclouds;
  const pts = p => { try { return p.visibleNodes.reduce((s, n) => s + (n.geometryNode ? n.geometryNode.numPoints : 0), 0); } catch (e) { return -1; } };
  return {viewer: true, n: pcs.length,
          clouds: pcs.map(p => ({name: p.name, visible: p.visible, nodes: p.visibleNodes.length, points: pts(p), attr: p.material.activeAttributeName})),
          budget: v.getPointBudget(), msg: document.getElementById('viz_msg').textContent,
          rows: Array.from(document.querySelectorAll('#viz_list li')).map(li => li.innerText.replace(/\\n/g, ' | ')),
          attrs: Array.from(document.querySelectorAll('#viz_attr option')).map(o => o.value), url: location.search}; }"""
results, failures = [], []


def check(name, ok, detail=""):
    results.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def new_page(p, url, logs):
    b = p.chromium.launch(args=ARGS)
    page = b.new_context(viewport={"width": 1280, "height": 800}).new_page()
    page.on("console", lambda m: logs.append((m.type, m.text[:240])))
    page.on("pageerror", lambda e: logs.append(("pageerror", str(e)[:240])))
    page.on("requestfailed", lambda r: logs.append(("requestfailed", r.url[-120:])))
    page.on("response", lambda r: logs.append(("http%d" % r.status, r.url[-120:])) if r.status >= 400 else None)
    page.goto(url, wait_until="load")
    return b, page


def wait_clouds(page, n, timeout=240000):
    page.wait_for_function("n => window.viewer && viewer.scene.pointclouds.length >= n && viewer.scene.pointclouds.every(p => p.visibleNodes.length > 0)",
                           arg=n, timeout=timeout)


def drawn_fraction(png: Path):
    im = np.array(Image.open(png).convert("RGB"))
    crop = im[80:780, 380:930].reshape(-1, 3).astype(int)        # centre of the render area, clear of both sidebars
    q = (crop // 16)
    vals, counts = np.unique(q, axis=0, return_counts=True)
    bg = vals[counts.argmax()]
    non_bg = float(np.mean(np.any(np.abs(q - bg) > 0, axis=1)))
    return non_bg, int(len(vals))


def errors(logs):
    bad = [l for l in logs if (l[0] in ("error", "pageerror", "requestfailed") or l[0].startswith("http")) and "favicon" not in l[1]]
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real"); ap.add_argument("--id")
    ap.add_argument("--multi"); ap.add_argument("--multi-store"); ap.add_argument("--extra-laz")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--shots", default="shots")
    a = ap.parse_args()
    shots = Path(a.shots); shots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        # 1. real dataset by id
        logs = []
        b, page = new_page(p, f"{a.real}/?pc={a.id}", logs)
        t0 = time.time(); wait_clouds(page, 1); load_s = time.time() - t0
        page.wait_for_timeout(10000)                                  # let more nodes stream in
        s = page.evaluate(STATS); png = shots / "viewer_real_pc_param.png"; page.screenshot(path=str(png))
        frac, ncol = drawn_fraction(png)
        check("real: opened via ?pc=<id>", s["n"] == 1 and s["clouds"][0]["visible"], json.dumps(s["clouds"]))
        check("real: octree nodes streamed", s["clouds"][0]["nodes"] > 3 and s["clouds"][0]["points"] > 100_000, f"{s['clouds'][0]['nodes']} nodes, {s['clouds'][0]['points']:,} pts, first nodes after {load_s:.0f}s")
        check("real: pixels were drawn", frac > 0.05 and ncol > 20, f"{frac*100:.0f}% of the centre area is not background, {ncol} colour bins")
        check("real: attribute list offered", "rgba" in s["attrs"] and "elevation" in s["attrs"] and "position" not in s["attrs"], ",".join(s["attrs"]))
        check("real: default colour is rgba", s["clouds"][0]["attr"] == "rgba", s["clouds"][0]["attr"])
        check("real: panel row shows verified", any("verified" in r and "not verified" not in r for r in s["rows"]), "; ".join(s["rows"]))
        page.select_option("#viz_attr", "elevation"); page.wait_for_timeout(4000)
        png2 = shots / "viewer_real_elevation.png"; page.screenshot(path=str(png2))
        s2 = page.evaluate(STATS); f2, c2 = drawn_fraction(png2)
        check("real: colour by elevation switches and still draws", s2["clouds"][0]["attr"] == "elevation" and f2 > 0.05, f"attr={s2['clouds'][0]['attr']}, drawn {f2*100:.0f}%")
        check("real: no page errors or failed requests", not errors(logs), "; ".join(f"{k}:{v}" for k, v in errors(logs)[:6]))
        b.close()

        # 2. real dataset by ?url=, unknown id, bad url
        logs = []; b, page = new_page(p, f"{a.real}/?url=/data/datasets/{a.id}/metadata.json", logs)
        wait_clouds(page, 1); s = page.evaluate(STATS)
        check("real: ?url= pointing at a registered dataset opens it as that dataset (one row, loaded)", s["n"] == 1 and len(s["rows"]) == 1 and "verified" in s["rows"][0], "; ".join(s["rows"])); b.close()

        logs = []; b, page = new_page(p, f"{a.real}/?pc=does-not-exist", logs); page.wait_for_timeout(3000); s = page.evaluate(STATS)
        check("unknown ?pc id gives a clear message", "Unknown dataset id 'does-not-exist'" in s["msg"] and a.id in s["msg"], s["msg"]); b.close()
        logs = []; b, page = new_page(p, f"{a.real}/?url=/data/nope/metadata.json", logs); page.wait_for_timeout(3000); s = page.evaluate(STATS)
        check("bad ?url gives a clear HTTP error", "HTTP 404" in s["msg"] and s["n"] == 0, s["msg"]); b.close()

        # 3. several datasets + live catalog reload
        logs = []; b, page = new_page(p, f"{a.multi}/", logs)
        wait_clouds(page, 1); s = page.evaluate(STATS)
        check("multi: a catalog with exactly one dataset opens it automatically", s["n"] == 1 and len(s["rows"]) == 1, "; ".join(s["rows"]))
        subprocess.run([f"{a.repo}/.venv/bin/python", "-m", "viz.ingest", "--store", a.multi_store, "add", a.extra_laz, "--force"],
                       cwd=a.repo, check=True, capture_output=True)
        page.click("#viz_reload"); page.wait_for_function("document.querySelectorAll('#viz_list li').length === 2", timeout=15000)
        s = page.evaluate(STATS)
        check("multi: 'reload list' shows a dataset added while the page is open (no page reload, no HTML change)", len(s["rows"]) == 2 and s["n"] == 1, "; ".join(s["rows"]))
        page.check("#viz_list li:nth-child(2) input[type=checkbox]"); wait_clouds(page, 2); s = page.evaluate(STATS)
        check("multi: second dataset loaded on demand; both visible", s["n"] == 2 and all(c["visible"] for c in s["clouds"]), json.dumps([c["name"] for c in s["clouds"]]))
        check("multi: address bar lists both ids (shareable)", s["url"].count("pc=") == 2, s["url"])
        page.select_option("#viz_attr", "intensity"); page.wait_for_timeout(1500); s = page.evaluate(STATS)
        check("multi: colour attribute applies to every loaded dataset", all(c["attr"] == "intensity" for c in s["clouds"]), json.dumps([c["attr"] for c in s["clouds"]]))
        page.uncheck("#viz_list li:nth-child(1) input[type=checkbox]"); page.wait_for_timeout(1500); s = page.evaluate(STATS)
        check("multi: unchecking hides a dataset (visible=false) and updates the URL", [c["visible"] for c in s["clouds"]] == [False, True] and s["url"].count("pc=") == 1, f"{[c['visible'] for c in s['clouds']]} {s['url']}")
        page.screenshot(path=str(shots / "viewer_multi_panel.png"))
        check("multi: no page errors", not errors(logs), "; ".join(f"{k}:{v}" for k, v in errors(logs)[:6])); b.close()

        # 4. an octree directory that is not in the catalog (removed from catalog.json, files still on disk) opens by URL
        subprocess.run([f"{a.repo}/.venv/bin/python", "-c", "import json,sys; p=sys.argv[1]+'/catalog.json'; d=json.load(open(p)); d['datasets']=[x for x in d['datasets'] if x['id']!='synth-ok']; json.dump(d,open(p,'w'))", a.multi_store], check=True)
        logs = []; b, page = new_page(p, f"{a.multi}/?url=/data/datasets/synth-ok/metadata.json", logs)
        wait_clouds(page, 1); s = page.evaluate(STATS)
        check("an octree that is not in the catalog opens by ?url= and is labelled 'opened by URL'", s["n"] == 1 and any("opened by URL" in r for r in s["rows"]), "; ".join(s["rows"]))
        check("... and the address bar keeps a shareable ?url= link", "url=" in s["url"] and "pc=" not in s["url"], s["url"]); b.close()

    (shots / "browser_results.json").write_text(json.dumps({"results": results, "failures": failures}, indent=2))
    print(f"\n{len(results) - len(failures)}/{len(results)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
