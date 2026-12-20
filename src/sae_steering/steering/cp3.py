"""Frozen-feature fits for the checkpoint 3 protocol. No model or test labels here."""

from typing import Any

import torch

from ..steering import sae_features as sf


def select_rows(index: Any, ids: list[int]) -> Any:
    lookup = {q: i for i, q in enumerate(index.tolist())}
    if len(lookup) != len(index) or len(ids) != len(set(ids)) or not set(ids) <= lookup.keys():
        raise ValueError("Invalid training indices")
    return torch.tensor([lookup[i] for i in ids])


def differences(
    cache: dict[str, Any], ids: list[int], matching_b: list[bool], swap: bool
) -> tuple[Any, Any]:
    # In the reversed presentation the matching option changes letter.
    idx = select_rows(cache["index"], ids)
    num = len(idx)
    if len(matching_b) != num:
        raise ValueError("Label length mismatch")
    signs = torch.tensor([(-1.0 if b else 1.0) for b in matching_b])[:, None, None]

    def diff(name: str) -> Any:
        table = cache[name].view(len(cache["index"]), 2, 2, -1)[idx]
        delta = table[:, :, 0] - table[:, :, 1]
        return signs * ((delta[:, 0:1] - delta[:, 1:2]) / 2 if swap else delta[:, 0:1])

    return diff("states").squeeze(1), diff("features").squeeze(1)


def fit_directions(
    caches: list[dict[str, Any]], ids: list[int], matching_b: list[bool], swap: bool
) -> tuple[Any, Any, int]:
    contrasts = [differences(c, ids, matching_b, swap) for c in caches]
    raw = torch.stack([v for v, _ in contrasts]).double().mean((0, 1))
    delta = torch.stack([v for _, v in contrasts]).double().mean(0)
    mean = delta.mean(0)
    scores = mean.abs() / delta.square().mean(0).sqrt().clamp_min(1e-12)
    scores[(delta != 0).sum(0) < 8] = 0
    feature = int(scores.argmax())
    if scores[feature] <= 0:
        raise ValueError("No supported SAE features")
    sae = sf.unit(caches[0]["decoder"][feature].double() * mean[feature])
    return sf.unit(raw.float()), sae, feature


def ridge(x: Any, matching_b: list[bool]) -> tuple[Any, Any]:
    """Ridge classification of the nonmatching letter with centered bracket states."""
    # Each question contributes one A and one B target. The centered intercept is zero.
    data = x.double().reshape(2 * len(matching_b), -1)
    center = data.mean(0)
    z = data - center
    target = torch.tensor([1.0 if b else -1.0 for b in matching_b], dtype=z.dtype)
    y = torch.stack([target, -target], 1).flatten()
    gram = z @ z.T
    penalty = gram.diagonal().mean().clamp_min(1e-12)
    gram.diagonal().add_(penalty)
    return center, z.T @ torch.linalg.solve(gram, y)
