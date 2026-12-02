"""Ranking, official-match ranks and retrieval summaries."""

import torch
from torch import Tensor


def rankings(scores: Tensor) -> tuple[Tensor, Tensor]:
    return (
        scores.argsort(dim=1, descending=True, stable=True),
        scores.T.argsort(dim=1, descending=True, stable=True),
    )


def official_ranks(order: Tensor, *, image_queries: bool) -> Tensor:
    queries = torch.arange(len(order), device=order.device)[:, None]
    matches = order // 5 == queries if image_queries else order == queries // 5
    return matches.to(torch.int64).argmax(dim=1) + 1


def metrics(ranks: Tensor, shortlist: int = 50) -> dict[str, float]:
    result = {f"r{k}": float((ranks <= k).float().mean()) for k in (1, 5, 10)}
    result["median_rank"] = float(ranks.float().quantile(0.5))
    result["shortlist_recall"] = float((ranks <= shortlist).float().mean())
    return result


@torch.inference_mode()
def rerank(
    scores: Tensor,
    order: Tensor,
    patches: Tensor,
    captions: Tensor,
    weight: Tensor,
    shortlist: int,
    *,
    image_queries: bool,
) -> Tensor:
    """Reorder only the shortlist, preserving all other candidate positions."""
    result = order.clone()
    for start in range(0, len(order), 16):
        stop = min(start + 16, len(order))
        candidates = order[start:stop, :shortlist]
        if image_queries:
            local = (captions[candidates] @ patches[start:stop].transpose(1, 2)).amax(dim=-1)
        else:
            # Process caption queries in blocks to bound the gathered patch tensor.
            selected = patches[candidates]
            local = torch.einsum("qkpd,qd->qkp", selected, captions[start:stop]).amax(dim=-1)
        revised = scores[start:stop].gather(1, candidates) + weight * local
        result[start:stop, : candidates.shape[1]] = candidates.gather(
            1, revised.argsort(dim=1, descending=True, stable=True)
        )
    return result
