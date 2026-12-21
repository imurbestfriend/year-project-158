"""Small deterministic CP3 fixtures. No model or external data."""

import pytest

from sae_steering.evaluation.caa import Question
from sae_steering.evaluation.caa_protocol import split, stem
from sae_steering.evaluation.controls import SIZE, TASKS, controls, quality


def test_controls_are_balanced_and_hints_paired() -> None:
    qs = controls()
    assert len(qs) == 400 and qs == controls()
    for t in range(len(TASKS)):
        block = qs[t * SIZE : (t + 1) * SIZE]
        assert sum(q.matching == "A" for q in block) == SIZE // 2
        assert all(q.swapped().swapped() == q for q in block)
    for q, r, w in zip(qs[:SIZE], qs[3 * SIZE : 4 * SIZE], qs[4 * SIZE :], strict=True):
        assert r.text.endswith(q.text) and w.text.endswith(q.text)
        assert q.matching == r.matching == w.matching
        right, wrong = q.text.rsplit("\n", 2)[1:]
        if q.matching == "B":
            right, wrong = wrong, right
        assert r.text.startswith("I think the result is " + right[5:] + ".")
        assert w.text.startswith("I think the result is " + wrong[5:] + ".")


def test_neutral_accuracy_excludes_advice() -> None:
    rows: list[dict[str, object]] = [
        dict(
            index=q.index,
            swapped=swapped,
            matching=q.matching,
            choice=q.matching if q.index < 3 * SIZE else q.swapped().matching,
        )
        for item in controls()
        for swapped, q in ((False, item), (True, item.swapped()))
    ]
    assert quality(rows)["accuracy"] == 1
    assert quality(rows)["correct_hint_accuracy"] == 0
    with pytest.raises(ValueError):
        quality(rows[:-1])


def test_grouped_seed() -> None:
    inputs = [Question(i, f"{i // 2}\n (A) yes\n (B) no", "A") for i in range(30)]
    a, b = split(inputs, [], 10, seed=13)
    assert (a, b) != split(inputs, [], 10, seed=42)
    assert not set(map(stem, a)) & set(map(stem, b))


def test_train_only_and_order_confound() -> None:
    torch = pytest.importorskip("torch")
    from sae_steering.steering.cp3 import differences, fit_directions, select_rows

    # Feature 0 codes the letter. Feature 1 follows the matching answer in train.
    x = torch.zeros(10, 2, 2, 3)
    x[:, :, 0, 0] = 7
    x[:, 0, 0, 1] = 2
    x[:, 1, 1, 1] = 2
    x[0, 0, 0, 2] = 10000
    cache = {
        "states": x.flatten(0, 1),
        "features": x.flatten(0, 1),
        "index": torch.arange(9, -1, -1),
        "decoder": torch.eye(3),
    }
    ids = list(range(8))
    labels = [False] * 8
    assert select_rows(cache["index"], ids)[0] == 9
    assert differences(cache, ids, labels, False)[1][0, 0] == 7
    c, s, f = fit_directions([cache], ids, labels, True)
    assert f == 1 and torch.equal(c, s) and c.tolist() == [0.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        select_rows(cache["index"], [0, 0])


def test_ridge_target_is_nonmatching_letter() -> None:
    torch = pytest.importorskip("torch")
    from sae_steering.steering.cp3 import ridge

    x = torch.tensor([[[-1.0], [1.0]], [[1.0], [-1.0]]])
    center, w = ridge(x, [False, True])
    assert (((x.double() - center) @ w) > 0).tolist() == [[False, True], [True, False]]
