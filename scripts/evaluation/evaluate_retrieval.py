"""Evaluate Flickr8k checkpoints and export A3 metrics and gallery artifacts."""

import platform
from importlib.metadata import PackageNotFoundError, version

import torch
from PIL import Image

from scripts.evaluation.analyze_retrieval_features import export_feature_analysis
from scripts.retrieval_common import prepare_run
from src.config.retrieval import write_json
from src.data.imgtxt_retrieval import atomic_save, read_features
from src.training.imgtxt_retrieval import controls, evaluate, inputs, load_checkpoint


def gallery(directory, data_root, images, references, results):
    output = directory / "gallery"
    output.mkdir(exist_ok=True)
    paired = [name for name in results if (directory / name / "test.pt").exists()]
    anchor = next((name for name in paired if name.endswith("-rerank")), paired[0])
    candidate = torch.load(directory / anchor / "test.pt", weights_only=True)
    reference_name = anchor.removesuffix("-rerank")
    reference = torch.load(directory / reference_name / "test.pt", weights_only=True)
    examples = {}
    thumbnails = set()
    for direction in ("image_to_text", "text_to_image"):
        image_queries = direction == "image_to_text"
        before = reference[direction]["ranks"]
        after = candidate[direction]["ranks"]
        delta = after - before
        selected = {}
        conditions = (
            ("hit", after == 1, after),
            ("improved", delta < 0, delta),
            ("worsened", delta > 0, -delta),
            ("miss", after > 5, after),
        )
        for label, condition, sort_by in conditions:
            for index in sort_by.argsort(stable=True).tolist():
                if bool(condition[index]) and index not in selected:
                    selected[index] = label
                    break
        for index in range(len(after)):
            if len(selected) == 4:
                break
            selected.setdefault(index, "additional")
        runs = {
            name: torch.load(directory / name / "test.pt", weights_only=True)[direction]
            for name in paired
        }
        cards = []
        for query, label in selected.items():
            image = query if image_queries else query // 5
            thumbnails.add(image)
            predictions = {}
            for name, run in runs.items():
                top = []
                for index in run["top5"][query].tolist():
                    candidate_image = index // 5 if image_queries else index
                    thumbnails.add(candidate_image)
                    top.append(
                        {
                            "image": images[candidate_image],
                            "caption": references[candidate_image][index % 5]
                            if image_queries
                            else None,
                            "official_match": candidate_image == image,
                        }
                    )
                predictions[name] = {"rank": int(run["ranks"][query]), "top5": top}
            cards.append(
                {
                    "category": label,
                    "image": images[image],
                    "query": None if image_queries else references[image][query % 5],
                    "references": references[image],
                    "models": predictions,
                }
            )
        examples[direction] = cards
    for index in thumbnails:
        with Image.open(data_root / "Flicker8k_Dataset" / images[index]) as image:
            thumbnail = image.convert("RGB")
            thumbnail.thumbnail((320, 320))
            thumbnail.save(output / images[index], quality=85)
    write_json(output / "gallery.json", examples)


def export_results(data_root, config, models, device, splits, output, cache, encoders):
    images, references = splits["test"]
    summaries = controls(cache, splits, config["shortlist"], config["seed"])
    for name in models:
        model_dir = output / name
        checkpoint = model_dir / "best.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        data = inputs(cache, config["models"][name], "test", splits["test"], saved["vocabulary"])
        model, scorer = load_checkpoint(checkpoint, data, device)
        model.eval()
        summary, ranks, top5 = evaluate(model, data, device, config["shortlist"], scorer)
        summaries[name] = {
            "checkpoint_epoch": saved["epoch"],
            "dimension": saved["dimension"],
            **summary,
        }
        atomic_save(
            {
                direction: {"ranks": rank, "top5": top}
                for direction, rank, top in zip(
                    ("image_to_text", "text_to_image"), ranks, top5, strict=True
                )
            },
            model_dir / "test.pt",
        )

    write_json(output / "metrics.json", summaries)
    write_json(output / "test-index.json", {"images": images, "captions": references})
    gallery(output, data_root, images, references, summaries)
    compact = output / "global-features"
    compact.mkdir(exist_ok=True)
    cache_stats = {}
    for name in sorted(encoders):
        for split, (files, captions) in splits.items():
            feature_path = cache / f"{name}-{split}.pt"
            entry = read_features(cache, name, split, files, captions)
            cache_stats[feature_path.name] = {
                "bytes": feature_path.stat().st_size,
                "source": entry.get("source"),
                "seconds": entry["seconds"],
                "peak_cuda_bytes": entry["peak_cuda_bytes"],
            }
            if split == "test" or (name == "resnet50" and split == "train"):
                atomic_save(
                    {**entry, "vectors": entry["vectors"].clone(), "patches": None},
                    compact / feature_path.name,
                )
    versions = {}
    for package in ("torch", "torchvision", "transformers", "Pillow"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    write_json(
        output / "compute.json",
        {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "packages": versions,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "features": cache_stats,
        },
    )
    analysis_files = []
    if config.get("feature_probe_size", 0):
        export_feature_analysis(data_root, config, models, device, splits["test"], output, cache)
        analysis_files.append("feature-analysis.json")
    files = [
        *analysis_files,
        *[
            path.relative_to(output).as_posix()
            for name in models
            for path in sorted((output / name).glob("epoch-*.pt"))
        ],
        "settings.json",
        "metrics.json",
        "test-index.json",
        "compute.json",
        *[
            f"{name}/{artifact}"
            for name in models
            for artifact in ("best.pt", "training.json", "test.pt")
        ],
        *[path.relative_to(output).as_posix() for path in sorted(compact.glob("*.pt"))],
        *[
            path.relative_to(output).as_posix()
            for path in sorted((output / "gallery").iterdir())
            if path.is_file() and path.suffix in {".jpg", ".json"}
        ],
    ]
    write_json(
        output / "manifest.json",
        {
            "files": {name: (output / name).stat().st_size for name in files},
        },
    )


def main():
    args, *run = prepare_run(__doc__, default_stage="evaluate")
    export_results(args.data, *run)


if __name__ == "__main__":
    main()
