"""Headless-Chromium check of the launcher with the unmodified, pinned OpenLiDARViewer.

Not collected by pytest (it drives a real browser). Run it in the pixi environment, which has playwright, pillow, numpy and laspy; Chromium is fetched
once with `pixi run browsers`. Uses a synthetic run only; no partner data is touched.

    pixi run python laz-loader/tests/browser_check.py [--shots DIR] [--gl vulkan --require-gpu]

Rendering: --gl swiftshader (default, software WebGL 2, works anywhere, slow) or --gl vulkan / --gl gl-egl (real GPU through ANGLE; the
NVIDIA graphics libraries must be visible to the browser process, see the README). The WebGL renderer string is printed and
--require-gpu fails the run if it still says SwiftShader.
"""
from __future__ import annotations

import argparse
import io
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GL_SETS = {
    "swiftshader": ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    "vulkan": ["--use-gl=angle", "--use-angle=vulkan", "--enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE", "--disable-vulkan-surface"],
    "gl-egl": ["--use-gl=angle", "--use-angle=gl-egl"],
}
COMMON_ARGS = ["--ignore-gpu-blocklist", "--no-sandbox"]
SHOT_TIMEOUT = 120_000
LOADED_MIN, EMPTY_MAX = 400, 300          # between the measured empty (~130) and loaded (800-2900) scores
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"   [{detail}]" if detail else ""), flush=True)
    return bool(ok)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def colour_variety(png: bytes) -> int:
    """Distinct 4-bit colours among the clearly coloured pixels of the central area.

    The synthetic pieces carry random RGB, so a loaded piece shows many colours; the viewer's own screens (open-file prompt, toolbar) show
    about a hundred. Measured (1210 x 900, 25 k points): loaded 2880 in software WebGL and 814 on the T4, empty viewer 127-129 on both. A plain
    'pixels that differ from the background' count does not separate them (the empty viewer scores higher), which is why this metric is used.
    """
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
    h, w, _ = a.shape
    c = a[int(h * .1):int(h * .8), int(w * .2):int(w * .8)]
    mask = (c.max(axis=2) - c.min(axis=2)) > 60
    return len({tuple(v) for v in (c >> 4)[mask]}) if mask.any() else 0


class Page:
    def __init__(self, ctx, base):
        self.page, self.base, self.problems = ctx.new_page(), base, []
        self.page.on("pageerror", lambda e: self.problems.append("pageerror: " + str(e)[:200]))
        self.page.on("console", lambda m: self.problems.append("console.error: " + m.text[:200]) if m.type == "error" else None)
        self.page.on("response", lambda r: self.problems.append(f"HTTP {r.status} {r.url[-80:]}") if r.status >= 400 and "favicon" not in r.url else None)

    def goto(self, path):
        self.page.goto(self.base + path, wait_until="load")

    def msg(self):
        return self.page.evaluate("document.getElementById('msg').textContent")

    def wait_msg(self, text, timeout=90):
        end = time.time() + timeout
        while time.time() < end:
            if text in self.msg():
                return True
            time.sleep(0.3)
        return False

    def viewer_says(self, text, timeout=45):
        end = time.time() + timeout
        last = ""
        while time.time() < end:
            try:
                last = self.page.frame_locator("iframe").locator("body").inner_text(timeout=3000)
            except Exception:
                last = ""
            if text in last:
                return True
            time.sleep(0.5)
        return False

    def frame_png(self):
        return self.page.screenshot(clip=self.page.locator("iframe").bounding_box(), timeout=SHOT_TIMEOUT)

    def renderer(self):
        return self.page.evaluate("""() => { const gl = document.createElement('canvas').getContext('webgl2'); if (!gl) return 'no WebGL 2';
            const e = gl.getExtension('WEBGL_debug_renderer_info'); return e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER); }""")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--py", default=sys.executable, help="interpreter that builds the demo run and starts the server (needs laspy; default: this one)")
    ap.add_argument("--shots", default="shots", help="where to write the screenshots (synthetic data only)")
    ap.add_argument("--gl", choices=sorted(GL_SETS), default="swiftshader", help="WebGL back-end (default: software)")
    ap.add_argument("--require-gpu", action="store_true", help="fail if the browser ends up on the software renderer")
    a = ap.parse_args()
    shots = Path(a.shots)
    shots.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        run = Path(subprocess.run([a.py, str(HERE / "make_demo_run.py"), tmp], check=True, capture_output=True, text=True).stdout.strip())
        port = free_port()
        server = subprocess.Popen([a.py, "-m", "laz_loader", "serve", "--out", str(run), "--port", str(port)], cwd=ROOT,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(80):
                try:
                    urllib.request.urlopen(base + "/api/manifest.json", timeout=1).read()
                    break
                except Exception:
                    time.sleep(0.25)
            else:
                print("server did not start:", server.stderr.read().decode()[-500:])
                return 2
            with sync_playwright() as p:
                browser = p.chromium.launch(args=GL_SETS[a.gl] + COMMON_ARGS)
                ctx = browser.new_context(viewport={"width": 1500, "height": 900})
                probe = Page(ctx, base)
                renderer = probe.renderer()
                probe.page.close()
                print("WebGL renderer:", renderer)
                if a.require_gpu:
                    check("the browser renders on the GPU, not in software", "swiftshader" not in renderer.lower() and renderer != "no WebGL 2", renderer)

                print("launcher without a piece")
                pg = Page(ctx, base)
                pg.goto("/")
                pg.page.wait_for_selector("#pieces li")
                n = pg.page.locator("#pieces li").count()
                first = pg.page.locator("#pieces li").first.inner_text()
                check("launcher lists every piece, top piece first", n == 4 and first.startswith("p01"), f"{n} pieces, first: {first.splitlines()[0]}")
                check("nothing is loaded into the viewer until a piece is chosen", pg.page.evaluate("document.getElementById('frame').getAttribute('src')") in (None, ""))
                check("previous is disabled, next is disabled (no piece chosen)", pg.page.evaluate("document.getElementById('prev').disabled && document.getElementById('next').disabled"))

                print("deep link to the top piece")
                pg = Page(ctx, base)
                pg.goto("/?piece=p01")
                check("launcher hands p01 to the viewer", pg.wait_msg("p01 handed to the viewer"), pg.msg()[:80])
                check("the viewer itself reports opening p01.laz", pg.viewer_says("Opened p01.laz"))
                time.sleep(4)
                png1 = pg.frame_png()
                (shots / "launcher_p01.png").write_bytes(pg.page.screenshot(timeout=SHOT_TIMEOUT))
                v1 = colour_variety(png1)
                check("points are drawn on the canvas (many colours)", v1 > LOADED_MIN, f"{v1} distinct colours")
                check("the viewer reports its navigation tools once a scan is open", pg.viewer_says("Orbit") and pg.viewer_says("Navigation"))

                print("next / previous")
                pg.page.click("#next")
                check("next opens p02", pg.wait_msg("p02 handed to the viewer") and pg.viewer_says("Opened p02.laz"))
                time.sleep(4)
                png2 = pg.frame_png()
                (shots / "launcher_p02.png").write_bytes(pg.page.screenshot(timeout=SHOT_TIMEOUT))
                v2 = colour_variety(png2)
                check("p02 is drawn and looks different from p01", v2 > LOADED_MIN and png1 != png2, f"{v2} distinct colours")
                pg.page.click("#prev")
                check("previous returns to p01", pg.wait_msg("p01 handed to the viewer") and pg.viewer_says("Opened p01.laz"))
                check("the address bar follows the piece", pg.page.url.endswith("/?piece=p01"), pg.page.url[-30:])
                check("no page errors, console errors or failed requests", not pg.problems, "; ".join(pg.problems[:3]))

                print("control: the same metric on a viewer with no file")
                pc = Page(ctx, base)
                pc.page.set_viewport_size({"width": 1210, "height": 900})
                pc.goto("/viewer.html?embed=1&measurements=1")
                pc.page.wait_for_selector("text=Open scan", timeout=30000)
                time.sleep(2)
                vc = colour_variety(pc.page.screenshot(timeout=SHOT_TIMEOUT))
                check("an empty viewer scores far below a loaded piece (the metric discriminates)", vc < EMPTY_MAX and v1 >= 3 * max(vc, 1), f"empty {vc} vs loaded {v1}")
                pc.page.close()

                print("unknown piece")
                pg2 = Page(ctx, base)
                pg2.goto("/?piece=p99")
                pg2.page.wait_for_selector("#pieces li")
                time.sleep(1)
                check("unknown id gives a message and loads nothing", "Unknown piece 'p99'" in pg2.msg() and pg2.page.evaluate("document.getElementById('frame').getAttribute('src')") in (None, ""), pg2.msg()[:70])

                print("standalone viewer")
                pg3 = Page(ctx, base)
                pg3.goto("/viewer.html")
                pg3.page.wait_for_selector("text=Open scan", timeout=30000)
                body = pg3.page.locator("body").inner_text()
                check("the full viewer shows its open-file screen", "Open scan" in body, body.splitlines()[0][:40] if body else "")
                check("no page errors on the standalone viewer", not pg3.problems, "; ".join(pg3.problems[:3]))
                browser.close()
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()

    bad = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(bad)} of {len(results)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
