"""Global dual encoder and residual patch scorer for Flickr8k."""

import torch
from torch import Tensor, nn
from torch.nn import functional


class DualEncoder(nn.Module):
    def __init__(self, vision_dim: int, text_dim: int, dimension: int, vocabulary_size: int):
        super().__init__()
        self.image_projection = nn.Linear(vision_dim, dimension)
        self.text_projection = nn.Linear(text_dim, dimension)
        self.embedding = (
            nn.Embedding(vocabulary_size, text_dim, padding_idx=0) if vocabulary_size else None
        )
        self.lstm = nn.LSTM(text_dim, text_dim, batch_first=True) if vocabulary_size else None

    def images(self, features: Tensor) -> Tensor:
        return functional.normalize(self.image_projection(features), dim=-1)

    def captions(self, inputs: Tensor) -> Tensor:
        if self.embedding is not None and self.lstm is not None:
            sequence, _ = self.lstm(self.embedding(inputs))
            last = inputs.ne(0).sum(dim=1).clamp_min(1) - 1
            inputs = sequence[torch.arange(len(sequence), device=sequence.device), last]
        return functional.normalize(self.text_projection(inputs), dim=-1)

    def forward(self, images: Tensor, captions: Tensor) -> Tensor:
        return self.images(images) @ self.captions(captions).T


class PatchScorer(nn.Module):
    """Learn a residual over a frozen global cosine score."""

    def __init__(self, patch_dim: int, dimension: int):
        super().__init__()
        self.patch_projection = nn.Linear(patch_dim, dimension)
        self.caption_projection = nn.Linear(dimension, dimension)
        self.weight = nn.Parameter(torch.tensor(0.1))

    def patches(self, features: Tensor) -> Tensor:
        return functional.normalize(self.patch_projection(features), dim=-1)

    def captions(self, embeddings: Tensor) -> Tensor:
        return functional.normalize(self.caption_projection(embeddings), dim=-1)

    def forward(self, patches: Tensor, captions: Tensor, global_scores: Tensor) -> Tensor:
        similarities = torch.einsum("ipd,cd->icp", self.patches(patches), self.captions(captions))
        return global_scores + self.weight * similarities.amax(dim=-1)
