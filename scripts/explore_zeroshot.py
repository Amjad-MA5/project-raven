"""Step 8 – zero-shot feasibility check (OWLv2) on ~10 ortho tiles. NOT the solution.
Device: cuda -> mps -> cpu. Model weights come from the public HF hub; no project data leaves the machine.
Outputs: explore/figs/zeroshot_<tile>.png, explore/zeroshot.json
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

TILE_DIR = Path("explore/cache/zs_tiles")

TILES = {  # name: (E, N) centre; 24 m tiles = ~960 px at 2.5 cm
    "junction_nw_W": (390128, 5883112), "junction_nw_E": (390158, 5883112), "junction_nw_S": (390135, 5883090),
    "interchange_n_shaft": (391140, 5882570), "interchange_n_storage": (391085, 5882620),
    "interchange_s_islands": (391215, 5882305), "interchange_s_outlet": (391250, 5882285),
    "road_north": (389950, 5883450), "road_mid": (390500, 5882860), "ramp_sw": (390960, 5882395),
}
PROMPTS = ["a manhole cover", "a storm drain grate", "a round metal lid on the ground", "a rectangular utility cover",
           "a concrete curb", "a construction vehicle"]
THR = 0.12


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def export_tiles():
    """run WITHOUT torch in the process (GDAL + torch libomp clash on macOS)"""
    sys.path.insert(0, "scripts")
    from explore_ortho import open_ortho
    from explore_ortho_crops import read
    TILE_DIR.mkdir(parents=True, exist_ok=True)
    src, _ = open_ortho()
    for name, (E, N) in TILES.items():
        Image.fromarray(read(src, E, N, 24.0)).save(TILE_DIR / f"{name}.png")
        print("tile", name, flush=True)


def main():
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    dev = device(); print("device", dev, flush=True)
    proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
    model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(dev).eval()
    res = {}
    cols = plt.cm.tab10(np.arange(len(PROMPTS)))
    for name, (E, N) in TILES.items():
        pil = Image.open(TILE_DIR / f"{name}.png").convert("RGB")
        img = np.asarray(pil)
        t0 = time.time()
        inp = proc(text=[PROMPTS], images=pil, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model(**inp)
        size = max(pil.size)  # OWLv2 pads to square
        det = proc.post_process_object_detection(out, threshold=THR, target_sizes=torch.tensor([[size, size]]))[0]
        dt = time.time() - t0
        boxes = det["boxes"].cpu().numpy(); scores = det["scores"].cpu().numpy(); labels = det["labels"].cpu().numpy()
        fig, ax = plt.subplots(figsize=(11, 11)); ax.imshow(img)
        recs = []
        for b, s, l in zip(boxes, scores, labels):
            w, h = b[2] - b[0], b[3] - b[1]
            if w * h > 0.25 * img.shape[0] * img.shape[1]:
                continue
            ax.add_patch(plt.Rectangle((b[0], b[1]), w, h, fill=False, ec=cols[l], lw=1.5))
            ax.text(b[0], b[1] - 3, f"{PROMPTS[l].replace('a ', '')} {s:.2f}", color=cols[l], fontsize=7, backgroundcolor=(0, 0, 0, 0.4))
            recs.append(dict(label=PROMPTS[l], score=round(float(s), 3), box_px=[round(float(v)) for v in b],
                             size_m=[round(float(w) * 0.0249, 2), round(float(h) * 0.0249, 2)]))
        ax.set_title(f"OWLv2 zero-shot – {name} ({E},{N}) 24 m tile, thr {THR}, {dt:.1f}s on {dev}")
        ax.axis("off"); fig.tight_layout(); fig.savefig(f"explore/figs/zeroshot_{name}.png", dpi=80); plt.close(fig)
        res[name] = dict(seconds=dt, n=len(recs), detections=recs)
        print(name, f"{dt:.1f}s", [(r["label"], r["score"]) for r in recs][:12], flush=True)
    Path("explore/zeroshot.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    export_tiles() if sys.argv[1:] == ["tiles"] else main()
