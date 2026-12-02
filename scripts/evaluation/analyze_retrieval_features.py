"""Export score distributions and paired perturbation ranks for Flickr8k retrieval."""

from random import Random

import torch

from src.config.retrieval import write_json
from src.data.imgtxt_retrieval import extract, read_features
from src.training.imgtxt_retrieval import (
    caption_tokens,
    inputs,
    load_checkpoint,
    project_embeddings,
)


def score_groups(images, captions, seed):
    """Compare each caption's own image to a random and the hardest other image."""
    scores = images @ captions.T
    columns = torch.arange(len(captions), device=scores.device)
    owners = columns // 5
    generator = torch.Generator().manual_seed(seed)
    offsets = torch.randint(1, len(images), (len(captions),), generator=generator)
    random_images = (owners + offsets.to(scores.device)) % len(images)
    matched = scores[owners, columns].tolist()
    random_negative = scores[random_images, columns].tolist()
    scores[owners, columns] = -torch.inf
    return {
        "matched": matched,
        "random_negative": random_negative,
        "hard_negative": scores.amax(dim=0).tolist(),
    }


def query_ranks(scores, query_ids, *, image_queries):
    order = scores.argsort(dim=1, descending=True, stable=True)
    candidates = order // 5 if image_queries else order
    owners = query_ids if image_queries else query_ids // 5
    return (candidates.eq(owners[:, None]).long().argmax(dim=1) + 1).tolist()


def export_feature_analysis(data_root, config, models, device, test, output, cache):
    images, references = test
    probe_models = {
        name for name in ("dinov2-small-lstm", "dinov2-small-distilbert") if name in models
    }
    rng = Random(config["seed"])
    indices = sorted(rng.sample(range(len(images)), min(config["feature_probe_size"], len(images))))
    probe_images = [images[index] for index in indices]
    probe_references = [references[index] for index in indices]
    shuffled = []
    for group in probe_references:
        captions = []
        for caption in group:
            words = caption.split()
            rng.shuffle(words)
            captions.append(" ".join(words))
        shuffled.append(captions)

    masked = {}
    shuffled_features = None
    if probe_models:
        for position in ("center", "top_left"):
            path = cache / f"probe-{position}"
            extract(
                data_root,
                {"test": (probe_images, probe_references)},
                path,
                config,
                device,
                {"dinov2-small"},
                pixel_mask=position,
            )
            masked[position] = read_features(
                path, "dinov2-small", "test", probe_images, probe_references
            )["vectors"]
        if "dinov2-small-distilbert" in probe_models:
            path = cache / "probe-shuffle"
            extract(
                data_root,
                {"test": (probe_images, shuffled)},
                path,
                config,
                device,
                {"distilbert"},
            )
            shuffled_features = read_features(path, "distilbert", "test", probe_images, shuffled)[
                "vectors"
            ]

    ii = torch.tensor(indices, device=device)
    ci = (ii[:, None] * 5 + torch.arange(5, device=device)).flatten()
    results = {}
    for name in models:
        spec = config["models"][name]
        if "base" in spec:
            continue
        checkpoint = output / name / "best.pt"
        vocab = torch.load(checkpoint, map_location="cpu", weights_only=True)["vocabulary"]
        data = inputs(cache, spec, "test", test, vocab)
        model, _ = load_checkpoint(checkpoint, data, device)
        image_inputs, caption_inputs, _ = data
        image_vectors, caption_vectors = project_embeddings(
            model, image_inputs, caption_inputs, device
        )
        result = {
            "score_groups_by_caption": score_groups(image_vectors, caption_vectors, config["seed"])
        }
        if name in probe_models:
            shuffled_input = caption_tokens(shuffled, vocab) if vocab else shuffled_features
            if shuffled_input is None:
                raise ValueError(f"missing shuffled features for {name}")
            with torch.inference_mode():
                result["caption_shuffle"] = {
                    "clean_rank": query_ranks(
                        caption_vectors[ci] @ image_vectors.T, ci, image_queries=False
                    ),
                    "shuffled_rank": query_ranks(
                        model.captions(shuffled_input.to(device)) @ image_vectors.T,
                        ci,
                        image_queries=False,
                    ),
                }
                result["image_mask"] = {
                    "clean_rank": query_ranks(
                        image_vectors[ii] @ caption_vectors.T, ii, image_queries=True
                    ),
                    **{
                        f"{position}_rank": query_ranks(
                            model.images(features.to(device)) @ caption_vectors.T,
                            ii,
                            image_queries=True,
                        )
                        for position, features in masked.items()
                    },
                }
        results[name] = result

    write_json(
        output / "feature-analysis.json",
        {
            "seed": config["seed"],
            "probe_image_indices": indices,
            "shuffled_captions": shuffled,
            "mask": "Normalized pixels zeroed in a square one quarter of the shorter side",
            "models": results,
        },
    )
