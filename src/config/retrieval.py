"""Resolve Flickr8k panel settings for the training and evaluation commands."""

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import torch

from src.config.io import load_config_values
from src.data.flickr8k import load_retrieval_splits


@dataclass(frozen=True)
class RetrievalConfig:
    seed: int
    epochs: int
    min_epochs: int
    patience: int
    batch_size: int
    learning_rate: float
    dimension: int
    temperature: float
    shortlist: int
    rerank_batch_size: int
    image_batch_size: int
    text_batch_size: int
    models: dict[str, dict[str, str | int]]
    checkpoint_epochs: list[int] = field(default_factory=list)
    feature_probe_size: int = 0


def load_retrieval_config(path: Path) -> dict:
    config = RetrievalConfig(**load_config_values(path, fields(RetrievalConfig)))
    if not 1 <= config.min_epochs <= config.epochs or config.patience < 1:
        raise ValueError("expected 1 <= min_epochs <= epochs and patience >= 1")
    if sorted(set(config.checkpoint_epochs)) != config.checkpoint_epochs or any(
        not 1 <= epoch <= config.epochs for epoch in config.checkpoint_epochs
    ):
        raise ValueError("checkpoint_epochs must be unique, sorted and within the epoch budget")
    for name, model in config.models.items():
        dimension = model.get("dimension", config.dimension)
        if type(dimension) is not int or dimension < 1:
            raise ValueError(f"invalid projection dimension for {name}")
        base = model.get("base")
        if base is not None:
            if not isinstance(base, str) or base not in config.models or base == name:
                raise ValueError(f"invalid global base model for {name}")
            if config.models[base].get("dimension", config.dimension) != dimension:
                raise ValueError(f"reranker {name} must use the same dimension as its base")
    if config.feature_probe_size < 0:
        raise ValueError("feature_probe_size must be nonnegative")
    return asdict(config)


def write_json(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2) + "\n")
    partial.replace(path)


def prepare_run(description: str | None, default_stage: str = "all"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/retrieval/flickr8k/panel.yaml")
    )
    parser.add_argument("--data", type=Path, default=Path("data/flickr8k"))
    parser.add_argument("--output", type=Path, required=True, help="Transferable A3 run directory")
    parser.add_argument("--cache", type=Path, help="Feature cache outside the output directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--models", nargs="+")
    if default_stage == "all":
        parser.add_argument(
            "--stage", choices=("all", "extract", "train", "evaluate"), default="all"
        )
    else:
        parser.set_defaults(stage=default_stage)
    parser.add_argument("--limit", type=int, help="Pilot limit per split")
    parser.add_argument("--epochs", type=int, help="Override the configured epoch cap")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 2:
        parser.error("--limit must be at least 2")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be at least 1")

    config = load_retrieval_config(args.config)
    if args.epochs is not None:
        config["epochs"] = args.epochs
        config["min_epochs"] = min(config["min_epochs"], args.epochs)
    selections = args.models or list(config["models"])
    if unknown := set(selections) - config["models"].keys():
        parser.error(f"unknown models: {', '.join(sorted(unknown))}")
    wanted = set(selections)
    wanted.update(
        spec["base"]
        for name, spec in config["models"].items()
        if name in selections and "base" in spec
    )
    models = sorted(wanted, key=lambda name: "base" in config["models"][name])

    device = torch.device(args.device)
    splits = load_retrieval_splits(args.data, args.limit)
    output = args.output
    cache = args.cache or output.with_name(output.name + "-features")
    if cache.resolve().is_relative_to(output.resolve()) or output.resolve().is_relative_to(
        cache.resolve()
    ):
        parser.error("--cache and --output must be separate directories")
    output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    settings = {"config": config, "limit": args.limit, "commit": commit}
    resolved = output / "settings.json"
    if resolved.exists() and json.loads(resolved.read_text()) != settings:
        parser.error("output settings differ from this run; use a separate output directory")
    write_json(resolved, settings)
    encoders = {"resnet50"}
    encoders.update(config["models"][name]["vision"] for name in models)
    if any(config["models"][name]["language"] == "distilbert" for name in models):
        encoders.add("distilbert")
    return args, config, models, device, splits, output, cache, encoders
