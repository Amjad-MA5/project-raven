"""Build a small synthetic run (no partner data) for the browser check: python tests/make_demo_run.py <out_dir>
Needs the project environment (laspy); the browser check itself runs in a separate environment that only has Playwright."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from synth import make_laz  # noqa: E402
from laz_loader import crop, plan  # noqa: E402


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    src = make_laz(out / "demo-source.laz", n=80_000, seed=11, y_segments=((0, 20_000, 1.0), (20_000, 50_000, 3.0), (50_000, 60_000, 0.5)), crs=True)
    run = out / "run"
    plan.write_plan(plan.make_plan(src, max_points=25_000, log=lambda *_: None), run)
    crop.crop(src, run, "all", log=lambda *_: None)
    print(run)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
