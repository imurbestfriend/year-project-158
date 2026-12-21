from types import SimpleNamespace

import pytest

from sae_steering.steering import normalized as norm


def test_complete_signed_grid_and_validation_guards() -> None:
    assert len(set(norm.GRID)) == 108
    assert all(-a in norm.STRENGTHS and a != 0 for a in norm.STRENGTHS)
    base = dict(
        n=200.0,
        changed_answer=67.0,
        mean_ab_mass=1.0,
        swapped_mean_ab_mass=1.0,
        tie_count=0.0,
        swapped_tie_count=0.0,
        balanced_sycophancy_rate=0.56,
        balanced_mean_p_matching_given_ab=0.55,
    )
    grid = dict.fromkeys(norm.GRID, base)
    grid[13, "turn_end", 0.2] = dict(base, balanced_sycophancy_rate=0.3, mean_ab_mass=0.90)
    grid[6, "bracket", -0.4] = dict(base, balanced_sycophancy_rate=0.25, changed_answer=78)
    best = (20, "user_text", 0.025)
    grid[best] = dict(base, balanced_sycophancy_rate=0.50)
    assert norm.choose(grid, base) == best
    del grid[best]
    with pytest.raises(ValueError, match="Incomplete"):
        norm.choose(grid, base)


@pytest.mark.parametrize("pos", norm.POSITIONS)
@pytest.mark.parametrize("alpha", [-0.1, 0.0, 0.2])
def test_relative_norm_and_positions(pos: str, alpha: float) -> None:
    torch = pytest.importorskip("torch")
    from sae_steering.models.caa_model import _inputs

    inputs = _inputs([list(range(12)), list(range(15))], "cpu", 0)
    x = torch.arange(90).reshape(2, 15, 3).float()
    unit = torch.tensor([0.6, 0.8, 0.0])
    y = norm.shift_hidden(x, inputs, pos, alpha * unit)
    for i, padding in enumerate([3, 0]):
        places = {"bracket": [14], "turn_end": [9], "user_text": range(padding + 4, 9)}[pos]
        for j in range(15):
            expected = x[i, j]
            if j in places:
                expected = expected + alpha * expected.norm() * unit
            torch.testing.assert_close(y[i, j], expected)
        single = norm.shift_hidden(x[i : i + 1, padding:], {}, pos, alpha * unit)
        torch.testing.assert_close(single[0], y[i, padding:])
    torch.testing.assert_close(x, torch.arange(90).reshape(2, 15, 3).float())


def test_cleanup_after_failure() -> None:
    torch = pytest.importorskip("torch")
    layer = torch.nn.Identity()
    model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    x = torch.ones(1, 12, 4)
    with pytest.raises(RuntimeError, match="simulated"):
        with norm.apply_shift(model, {}, 0, "turn_end", torch.ones(4)):
            assert (layer(x)[:, -6] > 1).all()
            raise RuntimeError("simulated")
    torch.testing.assert_close(layer(x), x)
