"""Construct contrastive directions in the frozen SAE decoder dictionary."""

import random
from typing import Any

import torch

SIZES = (1, 4, 16, 64)
STRENGTHS = tuple(sign * x for x in (0.01, 0.025, 0.05, 0.1, 0.2) for sign in (-1, 1))
RULE = (
    "For each train question average matching-minus-other activations across both orders. "
    "Rank by absolute mean / RMS across questions, require 8 nonzero pairs. "
    "Weight unit decoder directions by signed mean times decoder norm. "
    "Random control samples from five closest active features by firing rate "
    "outside top 64 without replacement, keeping weights, k and alpha."
)


def rank(acts: Any, count: int) -> tuple[Any, Any, Any, Any]:
    # dimensions: questions, presentation order, matching / other, SAE feature
    if acts.ndim != 4 or acts.shape[1:3] != (2, 2) or not torch.isfinite(acts).all():
        raise ValueError("Expected finite paired activations")
    diff = (acts[:, :, 0] - acts[:, :, 1]).mean(dim=1).double()
    mean = diff.mean(0)
    rms = diff.square().mean(0).sqrt()
    score = mean.abs() / rms.clamp_min(1e-12)
    score[(diff != 0).sum(0) < 8] = 0
    if (score > 0).sum().item() < count:
        raise ValueError("Too few supported features")
    top = score.argsort(descending=True, stable=True)[:count]
    frequency = (acts != 0).float().mean((0, 1, 2))
    return top, mean, score, frequency


def match_random(top: list[int], frequency: list[float], seed: int) -> list[int]:
    rng = random.Random(seed)
    pool = {i for i, x in enumerate(frequency) if x > 0}.difference(top)
    chosen = []
    for i in top:
        if not pool:
            raise ValueError("Too few active features for controls")
        nearest = sorted(pool, key=lambda j: (abs(frequency[j] - frequency[i]), j))[:5]
        j = rng.choice(nearest)
        pool.remove(j)
        chosen.append(j)
    return chosen


def unit(v: Any) -> Any:
    if not torch.isfinite(v).all() or v.norm() == 0:
        raise ValueError("Invalid steering direction")
    return (v / v.norm()).float()


def direction(decoder: Any, indices: list[int], weights: Any) -> Any:
    rows = decoder[indices].double()
    lengths = rows.norm(dim=1, keepdim=True)
    if (lengths == 0).any() or len(indices) != len(weights):
        raise ValueError("Bad decoder rows or coefficients")
    return unit(weights.double() @ (rows / lengths))
