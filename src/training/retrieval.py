"""Training primitives shared by the global models and the patch reranker."""

import torch
from torch import Tensor
from torch.nn import functional


def contrastive_loss(scores: Tensor, temperature: float) -> Tensor:
    """Each batch contains one caption per distinct image."""
    targets = torch.arange(len(scores), device=scores.device)
    logits = scores / temperature
    return (
        functional.cross_entropy(logits, targets) + functional.cross_entropy(logits.T, targets)
    ) / 2


def paired_batches(size: int, batch_size: int, generator: torch.Generator):
    for images in torch.randperm(size, generator=generator).split(batch_size):
        if len(images) > 1:
            captions = images * 5 + torch.randint(5, images.shape, generator=generator)
            yield images, captions
