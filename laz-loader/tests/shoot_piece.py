"""Open one piece, or one on-demand batch, of a running `laz_loader serve` in headless Chromium, orbit the camera, report the viewer's frame rate and
save a screenshot.

    pixi run python laz-loader/tests/shoot_piece.py --base http://127.0.0.1:8095 --piece p01 --gl vulkan --out p01.png
    pixi run python laz-loader/tests/shoot_piece.py --base http://127.0.0.1:8096 --query "center=390977.5,5882669.5&size=100&max_points=1000000" --out batch.png

Generic: works on any run. The screenshot shows the data, so keep it with the data (the output folder is git-ignored); do not commit it.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
from browser_check import COMMON_ARGS, GL_SETS, SHOT_TIMEOUT, Page  # noqa: E402

COUNT_FRAMES = """() => { window.__f = {n: 0, t0: performance.now(), t: performance.now()};
  (function loop() { window.__f.n++; window.__f.t = performance.now(); requestAnimationFrame(loop); })(); }"""
READ_FRAMES = "() => ({n: window.__f.n, s: (window.__f.t - window.__f.t0) / 1000})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8095")
    ap.add_argument("--piece", default="p01")
    ap.add_argument("--query", help="open an on-demand batch instead of a piece: the query string of /api/batch (a server started with --source)")
    ap.add_argument("--gl", choices=sorted(GL_SETS), default="vulkan")
    ap.add_argument("--out", default="piece.png")
    ap.add_argument("--orbit-seconds", type=float, default=4.0)
    ap.add_argument("--settle", type=float, default=6.0, help="seconds to let the viewer finish streaming the piece in")
    a = ap.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(args=GL_SETS[a.gl] + COMMON_ARGS)
        ctx = browser.new_context(viewport={"width": 1500, "height": 900})
        pg = Page(ctx, a.base)
        print("WebGL renderer:", pg.renderer())
        t0 = time.time()
        pg.goto(f"/?{a.query}" if a.query else f"/?piece={a.piece}")
        ok = pg.wait_msg("handed to the viewer" if a.query else f"{a.piece} handed to the viewer", timeout=240)
        print("launcher:", pg.msg()[:230], f"(after {time.time() - t0:.1f} s)")
        opened = pg.viewer_says("Opened " if a.query else f"Opened {a.piece}.laz", timeout=240)
        print("viewer says opened:", opened, f"(after {time.time() - t0:.1f} s)")
        time.sleep(a.settle)
        text = [l.strip() for l in pg.page.frame_locator("iframe").locator("body").inner_text().splitlines() if l.strip()]
        print("viewer text:", " | ".join(text)[:400])
        frame = next(f for f in pg.page.frames if f != pg.page.main_frame)
        frame.evaluate(COUNT_FRAMES)
        time.sleep(2.0)
        idle = frame.evaluate(READ_FRAMES)
        box = pg.page.locator("iframe").bounding_box()
        cx, cy, r = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, min(box["width"], box["height"]) / 6
        frame.evaluate(COUNT_FRAMES)
        pg.page.mouse.move(cx, cy)
        pg.page.mouse.down()
        steps, t_end = 0, time.time() + a.orbit_seconds
        while time.time() < t_end:
            ang = steps / 12
            pg.page.mouse.move(cx + r * math.sin(ang), cy + r * 0.4 * math.cos(ang))
            steps += 1
        pg.page.mouse.up()
        orbit = frame.evaluate(READ_FRAMES)
        print(f"frames per second, idle:  {idle['n'] / idle['s']:.1f}  ({idle['n']} frames in {idle['s']:.1f} s)")
        print(f"frames per second, orbit: {orbit['n'] / orbit['s']:.1f}  ({orbit['n']} frames in {orbit['s']:.1f} s, {steps} mouse moves)")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_bytes(pg.page.screenshot(timeout=SHOT_TIMEOUT))
        print("problems:", pg.problems[:5] or "none", "| screenshot:", a.out)
        browser.close()
    return 0 if ok and opened else 1


if __name__ == "__main__":
    sys.exit(main())
