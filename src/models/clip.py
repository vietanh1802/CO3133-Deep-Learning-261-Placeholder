"""Frozen CLIP towers and normalized embeddings for zero-shot retrieval."""

from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional


class FrozenCLIP:
    def __init__(self, checkpoint: str, device: torch.device):
        from transformers import CLIPModel, CLIPProcessor

        self.model = CLIPModel.from_pretrained(checkpoint).eval().requires_grad_(False).to(device)
        self.processor = CLIPProcessor.from_pretrained(checkpoint)
        self.device = device

    @torch.inference_mode()
    def images(self, files: list[Path], batch_size: int = 32) -> Tensor:
        embeddings = []
        for start in range(0, len(files), batch_size):
            images = []
            for path in files[start : start + batch_size]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            embeddings.append(self.model.get_image_features(**inputs).float().cpu())
        return functional.normalize(torch.cat(embeddings), dim=1)

    @torch.inference_mode()
    def captions(self, captions: list[str], batch_size: int = 128) -> Tensor:
        embeddings = []
        for start in range(0, len(captions), batch_size):
            inputs = self.processor(
                text=captions[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=self.model.config.text_config.max_position_embeddings,
                return_tensors="pt",
            ).to(self.device)
            embeddings.append(self.model.get_text_features(**inputs).float().cpu())
        return functional.normalize(torch.cat(embeddings), dim=1)
