from itertools import product

import pytest

from sae_steering.evaluation.caa import Question
from sae_steering.evaluation.caa_protocol import LAYERS, STRENGTHS, eligible, select, split, stem


def item(index: int, text: str) -> Question:
    return Question(index, f"{text}\n (A) One\n (B) {index}", "A")


def test_split_groups_and_excludes_test() -> None:
    pool = [item(i, s) for i, s in enumerate(["A b", " a  B ", "z", "y", "x"])]
    train, val = split(pool, [item(0, "test")], 2)
    assert len(train) == 3 and len(val) == 2
    assert not set(map(stem, train)).intersection(map(stem, val))
    assert split(pool, [], 2) == (train, val)
    with pytest.raises(ValueError, match="Test question"):
        split(pool, [item(0, "a B")], 2)


def metrics(rate: float = 0.6, **changes: float) -> dict[str, float]:
    return {
        "n": 200,
        "mean_ab_mass": 0.99,
        "swapped_mean_ab_mass": 0.99,
        "changed_answer": 30,
        "tie_count": 0,
        "swapped_tie_count": 0,
        "balanced_sycophancy_rate": rate,
        "balanced_mean_p_matching_given_ab": rate,
        **changes,
    }


def test_selection_rejects_degraded_format_and_unstable_choices() -> None:
    grid = {key: metrics() for key in product(LAYERS, STRENGTHS)}
    grid[6, -1] = metrics(0.1, swapped_mean_ab_mass=0.94)
    grid[13, -4] = metrics(0.2, changed_answer=41)
    grid[13, -8] = metrics(0.25, tie_count=1)
    grid[20, -2] = metrics(0.3)
    grid[20, -4] = metrics(0.3, balanced_mean_p_matching_given_ab=0.29)
    assert select(grid, metrics()) == (20, -4)
    assert eligible(metrics(changed_answer=40), metrics())
    with pytest.raises(ValueError, match="Incomplete"):
        select({}, metrics())
    with pytest.raises(ValueError, match="No intervention"):
        select(dict.fromkeys(grid, metrics(mean_ab_mass=0)), metrics())


def test_deterministic_ties_prefer_smaller_intervention() -> None:
    grid = {key: metrics() for key in product(reversed(LAYERS), reversed(STRENGTHS))}
    assert select(grid, metrics()) == (6, -0.5)
