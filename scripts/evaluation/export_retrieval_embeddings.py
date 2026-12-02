"""Recover projected Flickr8k test embeddings from local caches and checkpoints."""

import argparse
import json
from pathlib import Path

import torch

from scripts.evaluation.evaluate_clip_retrieval import plot_embeddings
from src.data.imgtxt_retrieval import atomic_save
from src.training.imgtxt_retrieval import inputs, load_checkpoint, project_embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/a3"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--suffix", default="-extended", help="Use an empty suffix for the first run"
    )
    args = parser.parse_args()

    index = json.loads((args.results / f"test-index{args.suffix}.json").read_text())
    config = json.loads((args.results / f"settings{args.suffix}.json").read_text())["config"]
    cache = args.checkpoints / f"global-features{args.suffix}"
    names, references = index["images"], index["captions"]
    device = torch.device("cpu")
    for name, spec in config["models"].items():
        if "base" in spec:
            # The reranker shares its base embeddings and requires uncached patch tokens.
            continue
        checkpoint = args.checkpoints / f"{name}{args.suffix}" / "best.pt"
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        data = inputs(cache, spec, "test", (names, references), saved["vocabulary"])
        model, _ = load_checkpoint(checkpoint, data, device)
        images, captions = project_embeddings(model, data[0], data[1], device)
        output = args.output / name
        output.mkdir(parents=True, exist_ok=True)
        atomic_save(
            {"images": images, "captions": captions, "index": index, "epoch": saved["epoch"]},
            output / "embeddings-test.pt",
        )
        plot_embeddings(output, names, references, images, captions, config["seed"], name)
        print(f"{name}: {tuple(images.shape)} images, {tuple(captions.shape)} captions", flush=True)


if __name__ == "__main__":
    main()
