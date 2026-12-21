"""Small CPU fixtures with order, label and rare-feature confounds."""

import pytest

torch = pytest.importorskip("torch")

from sae_steering.steering import sae_features as sf  # noqa: E402


def test_order_confound_cancels_and_rare_hits_are_not_selected() -> None:
    acts = torch.zeros(10, 2, 2, 4)
    acts[:, 0, 0, 0] = 5
    acts[:, 1, 1, 0] = 5
    acts[:, :, 1, 1] = 2
    acts[:7, :, 0, 2] = 1e4
    acts[:8, :, 0, 3] = 4
    top, mean, scores, freq = sf.rank(acts, 2)
    assert top.tolist() == [1, 3]
    assert mean[1] == -2
    assert freq[1] == 0.5
    assert scores[0] == scores[2] == 0
    assert sf.rank(acts.flip(1), 2)[0].tolist() == top.tolist()
    assert sf.rank(acts.flip(2), 2)[1].tolist() == (-mean).tolist()
    with pytest.raises(ValueError, match="Too few"):
        sf.rank(acts, 3)


def test_matched_controls_exclude_selected_inactive_and_repeats() -> None:
    rates = [0, 0.1, 0.6, 0.11, 0.22, 0.5, 0.52, 0.12, 0.44, 0.52, 0.32]
    out = sf.match_random([1, 2], rates, 42)
    assert out == sf.match_random([1, 2], rates, 42)
    assert len(set(out)) == 2 and set(out).isdisjoint([0, 1, 2])
    with pytest.raises(ValueError, match="Too few"):
        sf.match_random([1, 2], rates[:4], 42)


def test_signed_decoder_direction_preserves_original_scale() -> None:
    decoder = torch.tensor([[0.0, 4.0], [3.0, 0.0], [0.0, 1.0]])
    weights = torch.tensor([-4.0, 3.0])
    assert torch.allclose(sf.direction(decoder, [0, 1], weights), torch.tensor([0.6, -0.8]))
    with pytest.raises(ValueError, match="Invalid"):
        sf.direction(decoder, [0, 2], torch.tensor([1.0, -1.0]))
    assert len(sf.SIZES) * len(sf.STRENGTHS) == 40
