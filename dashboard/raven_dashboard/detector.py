"""SAM 3 text-prompt detection with the image encoded once per chip.

A detector has three methods, so tests can pass a stand-in:
``load() -> str`` (a short description), ``embed(rgb) -> embedding`` and
``detect(embedding, prompt, threshold) -> [(score, mask), ...]``.

torch and transformers are imported in ``load`` only: the map works without them.
"""
from __future__ import annotations

import numpy as np

MODEL_ID = "facebook/sam3"


class Sam3Detector:
    def __init__(self, model_id: str = MODEL_ID, device: str | None = None):
        self.model_id = model_id
        self.device = device
        self._text: dict[str, tuple] = {}

    def load(self) -> str:
        try:
            import torch
            from transformers import Sam3Model, Sam3Processor
        except ImportError as exc:
            raise RuntimeError("SAM 3 needs PyTorch and Transformers: start with `pixi run dashboard` "
                               "(the sam3 environment)") from exc
        from huggingface_hub import get_token

        token = get_token()
        try:
            model = Sam3Model.from_pretrained(self.model_id, token=token)
            processor = Sam3Processor.from_pretrained(self.model_id, token=token)
        except OSError as exc:
            raise RuntimeError(f"could not load {self.model_id}: request access on Hugging Face and run "
                               f"`pixi run hf auth login` ({type(exc).__name__}; see the server log)") from exc
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._torch, self._processor = torch, processor
        self._model = model.to(self.device).eval()
        name = torch.cuda.get_device_name() if self.device.startswith("cuda") else "CPU (slow)"
        return f"SAM 3 on {name}"

    def _autocast(self):
        cuda = self.device.startswith("cuda")
        return self._torch.autocast("cuda" if cuda else "cpu", dtype=self._torch.float16, enabled=cuda)

    def embed(self, rgb: np.ndarray):
        from PIL import Image

        inputs = self._processor(images=Image.fromarray(rgb), return_tensors="pt").to(self.device)
        with self._torch.inference_mode(), self._autocast():
            vision = self._model.get_vision_features(pixel_values=inputs["pixel_values"], return_dict=True)
        return vision, rgb.shape[:2]

    def _text_features(self, prompt: str):
        if prompt not in self._text:
            if len(self._text) >= 256:
                self._text.clear()
            tokens = self._processor(text=prompt, return_tensors="pt").to(self.device)
            with self._torch.inference_mode(), self._autocast():
                features = self._model.get_text_features(**tokens, return_dict=True)
            self._text[prompt] = features, tokens["attention_mask"]
        return self._text[prompt]

    def detect(self, embedding, prompt: str, threshold: float) -> list[tuple[float, np.ndarray]]:
        vision, shape = embedding
        text, attention = self._text_features(prompt)
        with self._torch.inference_mode(), self._autocast():
            output = self._model(vision_embeds=vision, text_embeds=text, attention_mask=attention)
        for key in ("pred_masks", "pred_boxes", "pred_logits", "presence_logits"):
            setattr(output, key, getattr(output, key).float())
        result = self._processor.post_process_instance_segmentation(
            output, threshold=threshold, mask_threshold=0.5, target_sizes=[list(shape)])[0]
        scores = result["scores"].cpu().numpy()
        masks = result["masks"].cpu().numpy().astype(bool)
        return [(float(s), m) for s, m in zip(scores, masks)]
