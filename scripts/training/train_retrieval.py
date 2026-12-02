"""Train the Flickr8k retrieval panel, with optional extraction and evaluation."""

from scripts.evaluation.evaluate_retrieval import export_results
from scripts.retrieval_common import prepare_run
from src.config.retrieval import write_json
from src.data.imgtxt_retrieval import extract
from src.training.imgtxt_retrieval import train


def main():
    args, config, models, device, splits, output, cache, encoders = prepare_run(__doc__)
    if args.stage in ("all", "extract"):
        extract(args.data, splits, cache, config, device, encoders)
    if args.stage in ("all", "train"):
        for name in models:
            log = output / name / "training.json"
            if log.exists() and (log.parent / "best.pt").exists():
                continue
            write_json(log, train(name, config, cache, splits, output, device))
    if args.stage in ("all", "evaluate"):
        export_results(args.data, config, models, device, splits, output, cache, encoders)


if __name__ == "__main__":
    main()
