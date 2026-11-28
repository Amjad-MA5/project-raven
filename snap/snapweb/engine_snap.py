"""SNAP engine: the model half of SNAP's iterative_gui_demo.py (class SegmentationModel), minus Qt and PyVista, so it runs on a headless GPU box.
Ported from neu-3dvi/SNAP (MIT, (c) 2025 neu-vi). STATUS: NOT RUN against the real model (no GPU in the sandbox this was written in). Its tensor plumbing is
tested with a stand-in model that has the shapes the GUI code implies (tests/test_engine_plumbing.py); the first real GPU run is the real test.

Engine interface used by the app (same for MockEngine):
    labels                      class names of the domain (the text head's vocabulary)
    set_tile(model_input)       encode a tile once: input encoder + PTv3 backbone, features stay on the device
    decode(prompts (M,3))   ->  masks (M,N) bool, tokens (M,512) float32, iou (M,) float32       one single-click prompt per row, model frame
    embed_text(str)         ->  (512,) CLIP text embedding
    classify(tokens)        ->  [(label, cosine), ...] against the class vocabulary
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np


def _snap_dataset_labels(snap_root, domain):
    """DemoDatset(domain).labels without importing datasets/__init__.py (it pulls in nuScenes, Waymo ... loaders)."""
    pkg = types.ModuleType("datasets"); pkg.__path__ = [str(Path(snap_root) / "datasets")]
    saved = sys.modules.get("datasets"); sys.modules["datasets"] = pkg
    try:
        sys.modules.pop("datasets.demo", None); sys.modules.pop("datasets.transforms", None)
        return list(importlib.import_module("datasets.demo").DemoDatset(domain=domain).labels)
    finally:
        if saved is not None:
            sys.modules["datasets"] = saved
        else:
            sys.modules.pop("datasets", None)


class SnapEngine:
    name = "snap"

    def __init__(self, snap_root, checkpoint, domain: str = "Aerial", *, device: str | None = None, chunk: int = 16, mask_threshold: float = 0.5,
                 label_template: str = "segment {c}", flash: bool | None = None, log=print, _components: dict | None = None):
        """flash: None = use flash-attn only if the GPU is Ampere or newer and flash_attn imports; False forces PTv3's plain attention (e.g. T4).
        label_template: wording of the class prompts. SNAP's training code (main.py) and python_demo.py use 'segment {c}'; the GUI uses 'a point cloud of a {c}'."""
        self.domain, self.chunk, self.mask_threshold, self.template, self.log = domain, chunk, mask_threshold, label_template, log
        if _components is not None:                                           # tests: stand-in model / CLIP, no torch weights, no GPU
            c = _components
            self.torch, self.model, self.clip_model, self.tokenize = c["torch"], c["model"], c["clip_model"], c["tokenize"]
            self.all_to_device, self.labels, self.device = c["all_to_device"], list(c["labels"]), c.get("device", "cpu")
            self.checkpoint_report = dict(missing=0, unexpected=0, total=0)
        else:
            import torch
            sys.path.insert(0, str(snap_root))
            if flash is None:
                try:
                    import flash_attn                                          # noqa: F401
                    flash = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
                except Exception:
                    flash = False
            import src.snap as snap_mod                                        # SNAP's model code (needs spconv, torch-scatter ...)
            if not flash:
                orig = snap_mod.PointTransformerV3.__init__
                def no_flash(self_, *a, **k):                                   # SNAP hard-codes enable_flash=True; override without editing the repo
                    k["enable_flash"] = False
                    orig(self_, *a, **k)
                snap_mod.PointTransformerV3.__init__ = no_flash
                log("flash-attn off (GPU is not Ampere+ or flash_attn is missing): PTv3 plain attention, untested path")
            import clip
            from utils.torch_helpers import all_to_device
            self.torch, self.tokenize, self.all_to_device = torch, clip.tokenize, all_to_device
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.model = snap_mod.SNAP(num_points=1, num_merge_blocks=1, use_pdnorm=True, return_mid_points=True).to(self.device).eval()
            self.checkpoint_report = self._load(checkpoint)
            self.clip_model, _ = clip.load("ViT-B/32", device=self.device)
            self.labels = _snap_dataset_labels(snap_root, domain)
        self._vocab = None
        self.model_input = None
        self.point_features = None

    # ---- weights -----------------------------------------------------------------------------------------------------------
    def _load(self, path):
        """The GUI loads with strict=False and discards the report, so a wrong file would silently run on random weights. Report it, refuse a mostly-missing load.
        Loaded with weights_only=True (SNAP's own GUI and demo use a plain torch.load, which would execute any code inside a pickle)."""
        try:                                                                  # weights_only: a checkpoint is a pickle, this refuses anything but tensors and plain containers
            sd = self.torch.load(path, map_location=self.device, weights_only=True)["model"]
        except Exception as e:
            raise RuntimeError(f"{path} is not a plain weights file (tensors and dicts only): {type(e).__name__}: {str(e)[:200]}") from e
        rep = self.model.load_state_dict(sd, strict=False)
        total = len(self.model.state_dict())
        out = dict(missing=len(rep.missing_keys), unexpected=len(rep.unexpected_keys), total=total, missing_examples=list(rep.missing_keys[:5]),
                   unexpected_modules=sorted({k.split(".")[0] for k in rep.unexpected_keys}))
        self.log(f"checkpoint {Path(path).name}: {out['missing']} of {total} model keys missing, {out['unexpected']} checkpoint tensors the model code does not define"
                 + (f" ({', '.join(out['unexpected_modules'])})" if out["unexpected_modules"] else ""))
        if total and out["missing"] > 0.05 * total:
            raise RuntimeError(f"{out['missing']} of {total} model weights were not found in {path}; wrong file, or not a SNAP checkpoint (e.g. {out['missing_examples']})")
        return out

    # ---- tile --------------------------------------------------------------------------------------------------------------
    def set_tile(self, model_input: dict) -> None:
        """model_input: the dict from bridge.prepare_tile (coord, grid_coord, color, condition, domain, offset). Same calls as the GUI's extract_backbone_features."""
        self.model_input = dict(model_input)
        data = self.all_to_device(dict(model_input), self.device)
        with self.torch.no_grad():
            data = self.model.run_input_encoder(data)
            self.point_features, _ = self.model.run_backbone(data)

    # ---- decoding ----------------------------------------------------------------------------------------------------------
    def decode(self, prompts: np.ndarray):
        t = self.torch
        prompts = np.asarray(prompts, dtype=np.float32).reshape(-1, 3)
        p = t.from_numpy(prompts).to(self.device).unsqueeze(1)                 # (M, 1, 3): one click per object, as the GUI does (it averages a click set first)
        logits, txts, ious = [], [], []
        with t.no_grad():
            for i in range(0, len(p), self.chunk):
                part = p[i:i + self.chunk]
                data_dict = {**self.model_input, "point": part, "point_offset": [part.shape[0]]}
                data_dict = self.all_to_device(data_dict, self.device)
                lg, txt, iou, *_ = self.model.run_mask_decoder(self.point_features, data_dict)
                logits.append(lg[0]); txts.append(txt[0]); ious.append(iou[0])
        masks = (t.cat(logits, 0).sigmoid() > self.mask_threshold).cpu().numpy()
        tokens = t.cat(txts, 0).float().cpu().numpy()
        iou = t.cat(ious, 0).reshape(len(masks), -1)[:, 0].float().cpu().numpy()
        return masks, tokens, iou

    # ---- text --------------------------------------------------------------------------------------------------------------
    def _encode(self, strings):
        t = self.torch
        with t.no_grad():
            tok = t.cat([self.tokenize(s) for s in strings]).to(self.device)
            return t.nn.functional.normalize(self.clip_model.encode_text(tok).float(), p=2, dim=1).cpu().numpy()

    def embed_text(self, text: str) -> np.ndarray:
        return self._encode([text])[0]

    def classify(self, tokens: np.ndarray):
        if self._vocab is None:
            self._vocab = self._encode([self.template.format(c=c) for c in self.labels])
        q = np.asarray(tokens, dtype=np.float64)
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        sim = q @ self._vocab.T.astype(np.float64)
        best = sim.argmax(axis=1)
        return [(self.labels[b], float(sim[i, b])) for i, b in enumerate(best)]
