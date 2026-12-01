"""Checkpoint selection and training for cached Flickr8k representations."""

import time
from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence

from src.data.flickr8k import tokenize
from src.data.imgtxt_retrieval import atomic_save, read_features, synchronize
from src.evaluation.retrieval import metrics, official_ranks, rankings, rerank
from src.models.retriever import DualEncoder, PatchScorer
from src.training.retrieval import contrastive_loss, paired_batches


def vocabulary(references):
    return {
        word: index
        for index, word in enumerate(
            sorted(
                {word for group in references for caption in group for word in tokenize(caption)}
            ),
            start=2,
        )
    }


def caption_tokens(references, vocab):
    return pad_sequence(
        [
            torch.tensor([vocab.get(word, 1) for word in tokenize(caption)] or [1])
            for group in references
            for caption in group
        ],
        batch_first=True,
    )


def inputs(cache, spec, split, data, vocab):
    images, references = data
    vision = read_features(cache, spec["vision"], split, images, references)
    if spec["language"] == "lstm":
        captions = caption_tokens(references, vocab)
    else:
        captions = read_features(cache, spec["language"], split, images, references)["vectors"]
    return vision["vectors"], captions, vision["patches"] if "base" in spec else None


def build_global(vision, text, vocab, dimension):
    return DualEncoder(
        vision.shape[1],
        128 if vocab else text.shape[1],
        dimension,
        len(vocab) + 2 if vocab else 0,
    )


@torch.inference_mode()
def project_embeddings(model, images, captions, device):
    return (
        torch.cat([model.images(chunk.to(device)) for chunk in images.split(256)]),
        torch.cat([model.captions(chunk.to(device)) for chunk in captions.split(256)]),
    )


@torch.inference_mode()
def evaluate(model, data, device, shortlist, scorer=None):
    images, captions, patches = data
    synchronize(device)
    start = time.perf_counter()
    image_vectors, text_vectors = project_embeddings(model, images, captions, device)
    scores = image_vectors @ text_vectors.T
    orders = rankings(scores)
    synchronize(device)
    global_seconds = time.perf_counter() - start
    rerank_seconds = None
    if scorer is not None:
        if patches is None:
            raise ValueError("DINOv2 patch features are required for reranking")
        start = time.perf_counter()
        patch_vectors = torch.cat(
            [
                scorer.patches(chunk.to(device=device, dtype=torch.float32))
                for chunk in patches.split(32)
            ]
        )
        text_vectors = scorer.captions(text_vectors)
        orders = (
            rerank(
                scores,
                orders[0],
                patch_vectors,
                text_vectors,
                scorer.weight,
                shortlist,
                image_queries=True,
            ),
            rerank(
                scores.T,
                orders[1],
                patch_vectors,
                text_vectors,
                scorer.weight,
                shortlist,
                image_queries=False,
            ),
        )
        synchronize(device)
        rerank_seconds = time.perf_counter() - start
    ranks = (
        official_ranks(orders[0], image_queries=True),
        official_ranks(orders[1], image_queries=False),
    )
    summary = {
        "image_to_text": metrics(ranks[0], shortlist),
        "text_to_image": metrics(ranks[1], shortlist),
        "global_seconds": global_seconds,
        "rerank_seconds": rerank_seconds,
    }
    return summary, tuple(x.cpu() for x in ranks), tuple(x[:, :5].cpu() for x in orders)


def load_checkpoint(path, data, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    images, captions, _ = data
    model = build_global(images, captions, saved["vocabulary"], saved["dimension"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    scorer = None
    if "scorer" in saved:
        scorer = PatchScorer(saved["patch_dim"], saved["dimension"]).to(device)
        scorer.load_state_dict(saved["scorer"])
        scorer.eval()
    return model, scorer


def train(name, config, cache, splits, directory, device):
    spec = config["models"][name]
    dimension = spec.get("dimension", config["dimension"])
    vocab = vocabulary(splits["train"][1]) if spec["language"] == "lstm" else {}
    training = inputs(cache, spec, "train", splits["train"], vocab)
    validation = inputs(cache, spec, "dev", splits["dev"], vocab)
    images, text, patches = training
    seed = config["seed"]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    if "base" in spec:
        if patches is None:
            raise ValueError("DINOv2 patch features are required for reranking")
        model, _ = load_checkpoint(directory / spec["base"] / "best.pt", training, device)
        model.requires_grad_(False)
        scorer = PatchScorer(patches.shape[-1], dimension).to(device)
    else:
        model = build_global(images, text, vocab, dimension).to(device)
        scorer = None
    optimized = model if scorer is None else scorer
    optimizer = torch.optim.AdamW(optimized.parameters(), lr=config["learning_rate"])
    model_dir = directory / name
    model_dir.mkdir(parents=True, exist_ok=True)
    best, best_epoch = -1.0, 0
    history = []
    stop_reason = "epoch_cap"
    batch_size = config["batch_size"] if scorer is None else config["rerank_batch_size"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, config["epochs"] + 1):
        optimized.train()
        synchronize(device)
        start = time.perf_counter()
        total_loss, examples = torch.zeros((), device=device), 0
        for ii, ci in paired_batches(len(images), batch_size, generator):
            image_batch, text_batch = images[ii].to(device), text[ci].to(device)
            if scorer is None:
                scores = model(image_batch, text_batch)
            else:
                with torch.no_grad():
                    caption_vectors = model.captions(text_batch)
                    global_scores = model.images(image_batch) @ caption_vectors.T
                if patches is None:
                    raise ValueError("Missing patch features")
                scores = scorer(
                    patches[ii].to(device=device, dtype=torch.float32),
                    caption_vectors,
                    global_scores,
                )
            loss = contrastive_loss(scores, config["temperature"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(ii)
            examples += len(ii)
        synchronize(device)
        seconds = time.perf_counter() - start
        loss_value = float(total_loss) / examples
        optimized.eval()
        summary, _, _ = evaluate(model, validation, device, config["shortlist"], scorer)
        score = (summary["image_to_text"]["r1"] + summary["text_to_image"]["r1"]) / 2
        history.append(
            {
                "epoch": epoch,
                "loss": loss_value,
                "training_seconds": seconds,
                "validation": summary,
                "selection_score": score,
            }
        )
        print(
            f"{name}: epoch {epoch}, loss={loss_value:.4f}, val mean R@1={score:.4f}",
            flush=True,
        )
        improved = score > best
        milestone = (
            scorer is None
            and dimension == config["dimension"]
            and epoch in config.get("checkpoint_epochs", ())
        )
        if improved or milestone:
            checkpoint = {
                "model": model.state_dict(),
                "vocabulary": vocab,
                "dimension": dimension,
                "epoch": epoch,
            }
            if scorer is not None and patches is not None:
                checkpoint.update(scorer=scorer.state_dict(), patch_dim=patches.shape[-1])
            if improved:
                best, best_epoch = score, epoch
                atomic_save(checkpoint, model_dir / "best.pt")
            if milestone:
                atomic_save(checkpoint, model_dir / f"epoch-{epoch:03d}.pt")
        if (
            epoch < config["epochs"]
            and epoch >= config["min_epochs"]
            and epoch - best_epoch >= config["patience"]
        ):
            stop_reason = "validation_plateau"
            print(
                f"{name}: validation plateau at epoch {epoch}, best epoch {best_epoch}",
                flush=True,
            )
            break
    return {
        "epochs": history,
        "best_epoch": best_epoch,
        "stop_reason": stop_reason,
        "trainable_parameters": sum(p.numel() for p in optimized.parameters() if p.requires_grad),
        "peak_cuda_bytes_including_validation": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    }


def controls(cache, splits, shortlist, seed):
    images, references = splits["test"]
    training_images, training_references = splits["train"]
    test = read_features(cache, "resnet50", "test", images, references)["vectors"]
    training = read_features(cache, "resnet50", "train", training_images, training_references)[
        "vectors"
    ]
    normalize = torch.nn.functional.normalize
    image_prior = normalize(test) @ normalize(training).mean(dim=0)
    counts = Counter(
        word for group in training_references for text in group for word in tokenize(text)
    )
    text_prior = []
    for group in references:
        for caption in group:
            words = tokenize(caption)
            text_prior.append(sum(counts[word] for word in words) / max(1, len(words)))
    size = len(images)
    image_order = image_prior.argsort(descending=True, stable=True).expand(size * 5, -1)
    text_order = torch.tensor(text_prior).argsort(descending=True, stable=True).expand(size, -1)
    generator = torch.Generator().manual_seed(seed)
    random_orders = rankings(torch.rand((size, size * 5), generator=generator))
    return {
        "image-only": {
            "text_to_image": metrics(official_ranks(image_order, image_queries=False), shortlist)
        },
        "text-only": {
            "image_to_text": metrics(official_ranks(text_order, image_queries=True), shortlist)
        },
        "random": {
            "image_to_text": metrics(
                official_ranks(random_orders[0], image_queries=True), shortlist
            ),
            "text_to_image": metrics(
                official_ranks(random_orders[1], image_queries=False), shortlist
            ),
        },
    }
