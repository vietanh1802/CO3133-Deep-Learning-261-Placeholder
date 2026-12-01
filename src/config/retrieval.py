"""Resolve Flickr8k panel settings for the training and evaluation commands."""

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from src.config.io import load_config_values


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
