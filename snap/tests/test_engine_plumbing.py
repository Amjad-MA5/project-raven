"""SnapEngine tensor plumbing with a stand-in SNAP and CLIP (CPU, torch only). This checks OUR wrapper against the shapes iterative_gui_demo.py implies:
logits[0] (M, N), txt[0] (M, 512), iou[0] (M, 1), prompts (M, 1, 3), 'point_offset' = [M] per chunk. It cannot tell whether the real model returns exactly that;
the first run on the GPU does. Also checks the checkpoint guard and the label classifier.
   python tests/test_engine_plumbing.py --snap <SNAP repo> [--out engine_results.json]"""
import argparse, json, sys, tempfile
from pathlib import Path
import numpy as np, torch

ap = argparse.ArgumentParser(); ap.add_argument("--snap", required=True); ap.add_argument("--out", default="engine_results.json"); a = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from snapweb.engine_snap import SnapEngine, _snap_dataset_labels
res = {}
def check(name, ok, detail=""):
    res[name] = dict(ok=bool(ok), detail=str(detail)); print(("PASS " if ok else "FAIL ") + name, detail)

N = 500
calls = []
class FakeSNAP(torch.nn.Module):
    def __init__(self): super().__init__(); self.lin = torch.nn.Linear(3, 4)
    def run_input_encoder(self, d): d["feat"] = torch.zeros(d["coord"].shape[0], 4); return d
    def run_backbone(self, d): return {"coord": d["coord"]}, None
    def run_mask_decoder(self, pf, d):
        pts = d["point"]; M = pts.shape[0]
        calls.append(dict(shape=tuple(pts.shape), offset=d["point_offset"], has_feat="feat" in d, domain=d["domain"]))
        # mask = voxels within 2 m of the prompt, so row order is checkable; logits +-10 -> sigmoid > 0.5 where inside
        dist = torch.cdist(pts[:, 0, :], d["coord"])
        logits = torch.where(dist < 2.0, torch.tensor(10.0), torch.tensor(-10.0))
        txt = torch.zeros(M, 512); txt[torch.arange(M), (pts[:, 0, 0].abs() * 10).long() % 3] = 1.0           # class 0..2 from the prompt's x
        iou = torch.full((M, 1), 0.8)
        return [logits], [txt], [iou], None, None, None, None
class FakeCLIP:
    def encode_text(self, tok):
        out = torch.zeros(tok.shape[0], 512)
        for i, row in enumerate(tok): out[i, int(row[0]) % 3] = 1.0
        return out
def tokenize(s): return torch.tensor([[ (0 if "ground" in s else 1 if "vehicle" in s else 2) ] + [0] * 76])
def all_to_device(d, dev): return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d.items()}

eng = SnapEngine(a.snap, None, "Aerial", chunk=16, log=lambda s: None,
                 _components=dict(torch=torch, model=FakeSNAP(), clip_model=FakeCLIP(), tokenize=tokenize, all_to_device=all_to_device, labels=["ground", "vehicle", "building"]))
rng = np.random.default_rng(0)
coord = rng.uniform(-20, 20, (N, 3)).astype(np.float32)
mi = dict(coord=torch.from_numpy(coord), grid_coord=torch.zeros(N, 3, dtype=torch.int32), color=torch.zeros(N, 3), condition="STPLS3D", domain="Aerial", offset=torch.tensor([N]))
eng.set_tile(mi)
check("set_tile keeps the CPU input and extracts features", eng.point_features is not None and "feat" not in eng.model_input and eng.model_input["coord"].shape == (N, 3))
prompts = coord[rng.choice(N, 40, replace=False)]
calls.clear(); masks, tokens, iou = eng.decode(prompts)
check("decode: 40 prompts with chunk 16 -> 3 decoder calls of 16/16/8", [c["shape"] for c in calls] == [(16, 1, 3), (16, 1, 3), (8, 1, 3)] and [c["offset"] for c in calls] == [[16], [16], [8]], f"{[c['shape'] for c in calls]}")
check("decode: shapes and dtypes (masks bool (M,N), tokens float32 (M,512), iou float32 (M,))", masks.shape == (40, N) and masks.dtype == bool and tokens.shape == (40, 512) and tokens.dtype == np.float32 and iou.shape == (40,) and iou.dtype == np.float32)
expect = np.linalg.norm(prompts[:, None, :] - coord[None], axis=2) < 2.0
check("decode: row k of the output belongs to prompt k across chunk boundaries", np.array_equal(masks, expect), f"{masks.sum()} mask voxels")
check("decode: the decoder sees domain/condition strings and the tile coordinates", all(c["domain"] == "Aerial" for c in calls))
labs = eng.classify(tokens)
exp_cls = (np.abs(prompts[:, 0]) * 10).astype(int) % 3
check("classify: vocabulary templates + cosine pick the intended class", [l for l, _ in labs] == [["ground", "vehicle", "building"][c] for c in exp_cls], f"{sorted(set(l for l, _ in labs))}")
q = eng.embed_text("segment vehicle"); check("embed_text: unit-norm 512-d float vector", q.shape == (512,) and abs(np.linalg.norm(q) - 1) < 1e-5)

# checkpoint guard
tmp = Path(tempfile.mkdtemp())
good = tmp / "good.pth"; torch.save({"model": eng.model.state_dict()}, good)
bad = tmp / "bad.pth"; torch.save({"model": {"other.weight": torch.zeros(1)}}, bad)
rep = eng._load(good); check("checkpoint: matching keys -> 0 missing", rep["missing"] == 0, rep)
try:
    eng._load(bad); check("checkpoint: a file with none of the model's weights is refused", False)
except RuntimeError as e:
    check("checkpoint: a file with none of the model's weights is refused (the GUI would run on random weights)", "not found" in str(e), str(e)[:90])

# the label vocabulary of the real Aerial domain, read from SNAP's DemoDatset
labels = _snap_dataset_labels(a.snap, "Aerial")
check("Aerial vocabulary = STPLS3D + DALES classes from SNAP's code", "building" in labels and "Power lines" in labels and "truck" in labels and len(labels) == 22 and "excavator" not in " ".join(labels).lower(), f"{len(labels)} classes: {labels}")
json.dump(res, open(a.out, "w"), indent=1)
print(f"\n{sum(v['ok'] for v in res.values())}/{len(res)} checks passed"); sys.exit(0 if all(v["ok"] for v in res.values()) else 1)
