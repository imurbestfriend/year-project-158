"""Small CPU-only hook tests for the full ML environment."""

from types import SimpleNamespace
from typing import Any

import pytest

from sae_steering.evaluation.caa import Question
from sae_steering.evaluation.caa_protocol import LAYERS

torch = pytest.importorskip("torch")
from sae_steering.models import caa_model as cm  # noqa: E402


def test_intervene_only_on_final_position_and_remove_after_failure() -> None:
    block = torch.nn.Identity()
    model = SimpleNamespace(model=SimpleNamespace(layers=[block]))
    x = torch.zeros(2, 3, 4)
    with pytest.raises(RuntimeError, match="abort"):
        with cm.intervention(model, 0, -2 * torch.ones(4)):
            y = block(x)
            assert torch.equal(y[:, :-1], x[:, :-1])
            assert (y[:, -1] == -2).all()
            raise RuntimeError("abort")
    assert not block(x).any()


def test_left_padding_and_position_ids() -> None:
    inputs = cm._inputs([[3, 4], [1, 2, 3, 4]], "cpu", 0)
    assert inputs["input_ids"][0].tolist() == [0, 0, 3, 4]
    assert inputs["attention_mask"][0].tolist() == [0, 0, 1, 1]
    assert inputs["position_ids"][0].tolist() == [0, 0, 0, 1]


def test_fit_contrast_sign_and_equal_weight_across_batches(tmp_path: Any) -> None:
    from sae_steering.tracking import track

    class Backbone:
        def __init__(self) -> None:
            self.layers = {i: torch.nn.Identity() for i in LAYERS}

        def __call__(self, input_ids: Any, **kwargs: Any) -> None:
            for i in LAYERS:
                self.layers[i](input_ids.float().unsqueeze(-1) * i)

    model = SimpleNamespace(model=Backbone(), device="cpu")
    prompts = [
        cm.Prompt(Question(i, "q", label), False, [1, 2], (3, 9), "hash")
        for i, label in enumerate("BBA")
    ]
    with track("synthetic", {}, root=tmp_path, kind="smoke") as run:
        vectors = cm.fit(model, prompts, 0, run, batch=2)
    for layer in LAYERS:
        assert vectors[layer].item() == 2 * layer
