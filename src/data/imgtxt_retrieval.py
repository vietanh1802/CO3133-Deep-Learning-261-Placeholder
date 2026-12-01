"""Extract and cache frozen Flickr8k features in official split order."""

import hashlib
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50

DINOV2 = "facebook/dinov2-small"
DISTILBERT = "distilbert/distilbert-base-uncased"


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def atomic_save(value, path: Path):
    partial = path.with_suffix(".partial")
    torch.save(value, partial)
    os.replace(partial, path)


def split_fingerprint(images, references):
    payload = json.dumps([images, references], ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


@torch.inference_mode()
def extract(root, splits, output, config, device, wanted, *, pixel_mask=None):
    if pixel_mask not in (None, "center", "top_left"):
        raise ValueError(f"Unknown pixel mask: {pixel_mask}")
    output.mkdir(parents=True, exist_ok=True)
    for name in sorted(wanted):
        pending = []
        for split, (images, references) in splits.items():
            path = output / f"{name}-{split}.pt"
            fingerprint = split_fingerprint(images, references)
            if path.exists():
                cached = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                if cached["fingerprint"] != fingerprint or cached.get("pixel_mask") != pixel_mask:
                    raise ValueError(f"Stale feature cache: {path}")
                continue
            pending.append((images, references, path, fingerprint))
        if not pending:
            continue

        if name == "resnet50":
            weights = ResNet50_Weights.IMAGENET1K_V2
            source = weights.url
            model = resnet50(weights=weights)
            model.fc = torch.nn.Identity()
            processor = weights.transforms()
        else:
            from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

            if name == "distilbert":
                model = AutoModel.from_pretrained(DISTILBERT)
                processor = AutoTokenizer.from_pretrained(DISTILBERT)
            else:
                model = AutoModel.from_pretrained(DINOV2)
                processor = AutoImageProcessor.from_pretrained(DINOV2, use_fast=False)
            source = f"{model.name_or_path}@{model.config._commit_hash}"

        model.to(device).eval()
        for images, references, path, fingerprint in pending:
            synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            vectors, patches = [], []
            if name == "distilbert":
                captions = [caption for group in references for caption in group]
                size = config["text_batch_size"]
                for start_index in range(0, len(captions), size):
                    batch = processor(
                        captions[start_index : start_index + size],
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                    ).to(device)
                    states = model(
                        input_ids=batch.input_ids, attention_mask=batch.attention_mask
                    ).last_hidden_state
                    mask = batch.attention_mask.unsqueeze(-1)
                    vectors.append(((states * mask).sum(1) / mask.sum(1)).cpu())
            else:
                size = config["image_batch_size"]
                for start_index in range(0, len(images), size):
                    batch = []
                    for image in images[start_index : start_index + size]:
                        with Image.open(root / "Flicker8k_Dataset" / image) as photo:
                            batch.append(photo.convert("RGB"))
                    if name == "resnet50":
                        vectors.append(
                            model(torch.stack([processor(x) for x in batch]).to(device)).cpu()
                        )
                    else:
                        inputs = processor(images=batch, return_tensors="pt").to(device)
                        if pixel_mask is not None:
                            pixels = inputs.pixel_values
                            height, width = pixels.shape[-2:]
                            side = min(height, width) // 4
                            y = (height - side) // 2 if pixel_mask == "center" else 0
                            x = (width - side) // 2 if pixel_mask == "center" else 0
                            pixels[..., y : y + side, x : x + side] = 0
                        states = model(**inputs).last_hidden_state
                        vectors.append(states[:, 0].cpu())
                        if pixel_mask is None:
                            patches.append(states[:, 1:].to(device="cpu", dtype=torch.float16))
            synchronize(device)
            atomic_save(
                {
                    "source": source,
                    "pixel_mask": pixel_mask,
                    "fingerprint": fingerprint,
                    "vectors": torch.cat(vectors),
                    "patches": torch.cat(patches) if patches else None,
                    "seconds": time.perf_counter() - start,
                    "peak_cuda_bytes": torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None,
                },
                path,
            )
        del model


def read_features(root: Path, encoder: str, split: str, images, references):
    path = root / f"{encoder}-{split}.pt"
    features = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if features["fingerprint"] != split_fingerprint(images, references):
        raise ValueError(f"Feature cache does not match the split: {path}")
    return features
