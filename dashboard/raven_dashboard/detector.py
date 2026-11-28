"""SAM 3 road segmentation with the text prompt ``road``.

A segmenter has two methods, so tests can pass a stand-in:
``load() -> str`` (a short description) and ``segment(rgb, floor) -> confidence``,
a ``uint8`` image where a pixel holds the score (in percent) of the best road
mask covering it, and 0 where no mask with at least ``floor`` covers it.

torch and transformers are imported in ``load`` only: the map works without them.
"""
from __future__ import annotations

import numpy as np

MODEL_ID = "facebook/sam3"
PROMPT = "road"


class Sam3Road:
    def __init__(self, model_id: str = MODEL_ID, device: str | None = None):
        self.model_id = model_id
        self.device = device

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
        tokens = processor(text=PROMPT, return_tensors="pt").to(self.device)
        with torch.inference_mode(), self._autocast():           # the prompt never changes: encode it once
            self._text = self._model.get_text_features(**tokens, return_dict=True)
        self._attention = tokens["attention_mask"]
        name = torch.cuda.get_device_name() if self.device.startswith("cuda") else "CPU (slow)"
        return f"SAM 3 on {name}"

    def _autocast(self):
        cuda = self.device.startswith("cuda")
        return self._torch.autocast("cuda" if cuda else "cpu", dtype=self._torch.float16, enabled=cuda)

    def segment(self, rgb: np.ndarray, floor: float) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        inputs = self._processor(images=Image.fromarray(rgb), return_tensors="pt").to(self.device)
        with torch.inference_mode(), self._autocast():
            output = self._model(pixel_values=inputs["pixel_values"], text_embeds=self._text,
                                 attention_mask=self._attention)
        for key in ("pred_masks", "pred_boxes", "pred_logits", "presence_logits"):
            setattr(output, key, getattr(output, key).float())
        result = self._processor.post_process_instance_segmentation(
            output, threshold=floor, mask_threshold=0.5, target_sizes=[list(rgb.shape[:2])])[0]
        confidence = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for score, mask in zip(result["scores"].tolist(), result["masks"]):
            selected = mask.bool().cpu().numpy()
            confidence[selected] = np.maximum(confidence[selected], round(score * 100))
        return confidence
