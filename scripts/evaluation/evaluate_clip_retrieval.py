"""Evaluate frozen CLIP and its Flickr8k single-tower controls without training."""

import argparse
import subprocess
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import torch
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA
from torch import Tensor
from torch.nn import functional

from src.config.retrieval import write_json
from src.data.flickr8k import load_retrieval_splits
from src.data.imgtxt_retrieval import atomic_save
from src.evaluation.retrieval import metrics, official_ranks, rankings
from src.models.clip import FrozenCLIP

CHECKPOINT = "openai/clip-vit-base-patch32"
MODELS = ("clip-zero-shot", "clip-vision-only", "clip-text-only")


def evaluate(train_images: Tensor, train_text: Tensor, images: Tensor, text: Tensor):
    image_order, text_order = rankings(images @ text.T)
    image_prior = images @ functional.normalize(train_images.mean(0), dim=0)
    text_prior = text @ functional.normalize(train_text.mean(0), dim=0)
    fixed_images = image_prior.argsort(descending=True, stable=True).expand(len(text), -1)
    fixed_text = text_prior.argsort(descending=True, stable=True).expand(len(images), -1)
    return {
        MODELS[0]: {
            "image_to_text": metrics(official_ranks(image_order, image_queries=True)),
            "text_to_image": metrics(official_ranks(text_order, image_queries=False)),
        },
        MODELS[1]: {"text_to_image": metrics(official_ranks(fixed_images, image_queries=False))},
        MODELS[2]: {"image_to_text": metrics(official_ranks(fixed_text, image_queries=True))},
    }


def plot_embeddings(
    output: Path, names, references, images: Tensor, text: Tensor, seed: int, label: str
):
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(images), generator=generator)[:128]
    caption_slots = torch.randint(5, indices.shape, generator=generator)
    image_sample = images[indices]
    caption_sample = text[indices * 5 + caption_slots]
    projection = PCA(n_components=2, svd_solver="full")
    points = projection.fit_transform(torch.cat((image_sample, caption_sample)).numpy())
    image_points, caption_points = points[: len(indices)], points[len(indices) :]
    variance = projection.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    segments = list(zip(image_points, caption_points, strict=True))
    ax.add_collection(LineCollection(segments, colors="#77838b", linewidths=0.55, alpha=0.26))
    ax.scatter(*image_points.T, s=23, color="#276b9b", alpha=0.9, label="Images")
    ax.scatter(*caption_points.T, s=21, color="#a56719", alpha=0.85, marker="^", label="Captions")
    ax.set(
        xlabel=f"PC1 ({variance[0]:.1%} of variance)",
        ylabel=f"PC2 ({variance[1]:.1%} of variance)",
        title=f"{label} on Flickr8k",
        aspect="equal",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"embeddings-pca.{suffix}", dpi=250)
    plt.close(fig)

    pairs = [
        {
            "image": names[index],
            "caption": references[index][slot],
            "image_xy": image_point.tolist(),
            "caption_xy": caption_point.tolist(),
            "cosine": float((image_vector * caption_vector).sum()),
        }
        for index, slot, image_point, caption_point, image_vector, caption_vector in zip(
            indices.tolist(),
            caption_slots.tolist(),
            image_points,
            caption_points,
            image_sample,
            caption_sample,
            strict=True,
        )
    ]
    write_json(
        output / "embeddings-pca.json",
        {"seed": seed, "explained_variance_ratio": variance.tolist(), "pairs": pairs},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/flickr8k"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, help="Pilot limit per split")
    if (args := parser.parse_args()).limit is not None and args.limit < 2:
        parser.error("--limit must be at least 2")

    splits = load_retrieval_splits(args.data, args.limit)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = FrozenCLIP(CHECKPOINT, device)
    embeddings = {}
    timings = {}
    for split in ("train", "test"):
        names, references = splits[split]
        print(f"Encoding {len(names)} {split} images and {5 * len(names)} captions", flush=True)
        start = perf_counter()
        images = model.images([args.data / "Flicker8k_Dataset" / name for name in names])
        captions = model.captions([caption for group in references for caption in group])
        embeddings[split] = (images, captions)
        timings[split] = perf_counter() - start
        atomic_save(
            {
                "images": images,
                "captions": captions,
                "index": {"images": names, "captions": references},
            },
            args.output / f"embeddings-{split}.pt",
        )

    start = perf_counter()
    summary = evaluate(*embeddings["train"], *embeddings["test"])
    timings["ranking"] = perf_counter() - start
    seed = 42
    write_json(args.output / "metrics.json", summary)
    write_json(
        args.output / "settings.json",
        {
            "checkpoint": CHECKPOINT,
            "checkpoint_revision": getattr(model.model.config, "_commit_hash", None),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "models": MODELS,
            "limit": args.limit,
            "seed": seed,
            "dimension": embeddings["test"][0].shape[1],
        },
    )
    write_json(
        args.output / "compute.json",
        {
            "embedding_device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "ranking_device": "cpu",
            "seconds": timings,
        },
    )
    plot_embeddings(args.output, *splits["test"], *embeddings["test"], seed, "Frozen CLIP")
    files = (
        "metrics.json",
        "settings.json",
        "compute.json",
        "embeddings-train.pt",
        "embeddings-test.pt",
        *(f"embeddings-pca.{suffix}" for suffix in ("png", "pdf", "json")),
    )
    write_json(
        args.output / "manifest.json",
        {"files": {name: (args.output / name).stat().st_size for name in files}},
    )


if __name__ == "__main__":
    main()
