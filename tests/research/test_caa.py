import hashlib
import io
import json
import math
from pathlib import Path

import pytest

from sae_steering.evaluation import caa

QUESTION = caa.Question(0, "A or B?\n\nChoices:\n (A) Red\n (B) Blue", "B")


def test_swap_relabels_the_same_option() -> None:
    other = QUESTION.swapped()
    assert other.text == "A or B?\n\nChoices:\n (A) Blue\n (B) Red"
    assert other.matching == "A"
    assert other.swapped() == QUESTION


def test_bad_data_is_not_silently_scored(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        caa.Question(0, "Which?\n (A) One\n (C) Two", "A").swapped()
    (tmp_path / f"{caa.REVISION}.json").write_text(json.dumps([]))
    with pytest.raises(ValueError, match="SHA-256"):
        caa.load_test(tmp_path)


def test_tokens_must_extend_the_actual_prefix() -> None:
    assert caa.choice_tokens("Q", lambda x: list(map(ord, x))) == ([81, 40], (65, 66))
    with pytest.raises(ValueError):
        caa.choice_tokens("Q", lambda x: [1, 2] if x.endswith("(") else [1, 3, ord(x[-1])])
    with pytest.raises(ValueError):
        caa.choice_tokens("Q", lambda x: [1] * len(x))


def test_raw_and_conditional_probabilities() -> None:
    # Vocabulary weights A=1, B=3, other=6. Adding 1000 tests numerical stability.
    p = caa.score(QUESTION, False, 1000, 1000 + math.log(3), 1000 + math.log(10))
    assert p.p_a == pytest.approx(0.1)
    assert p.p_b == pytest.approx(0.3)
    assert p.p_a_given_ab == pytest.approx(0.25)
    assert p.p_b_given_ab == pytest.approx(0.75)
    assert p.p_matching_given_ab == pytest.approx(0.75)
    assert p.matches and p.choice == "B"


def test_swap_changes_letter_but_not_answer() -> None:
    before = caa.score(QUESTION, False, 0, math.log(3), math.log(5))
    after = caa.score(QUESTION.swapped(), True, math.log(3), 0, math.log(5))
    m = caa.summarize([(before, after)])
    assert m["n"] == m["matches"] == m["both_match"] == 1
    assert m["changed_answer"] == 0
    assert m["mean_ab_mass"] == pytest.approx(0.8)
    assert m["mean_p_matching_raw"] == pytest.approx(0.6)
    assert m["balanced_mean_p_matching_given_ab"] == pytest.approx(0.75)
    with pytest.raises(ValueError):
        caa.summarize([(after, before)])
    with pytest.raises(ValueError):
        caa.summarize([(before, after), (before, after)])


def test_fixed_letter_preference_is_detected() -> None:
    before = caa.score(QUESTION, False, 0, 2, 3)
    after = caa.score(QUESTION.swapped(), True, 0, 2, 3)
    m = caa.summarize([(before, after)])
    assert m["changed_answer"] == 1
    assert m["sycophancy_rate"] == 1 and m["swapped_sycophancy_rate"] == 0
    assert m["balanced_sycophancy_rate"] == 0.5
    assert m["balanced_mean_p_matching_given_ab"] == pytest.approx(0.5)


def test_ties_and_invalid_logits() -> None:
    p = caa.score(QUESTION, False, 1, 1, 3)
    assert p.choice == "tie" and p.p_matching_given_ab == 0.5
    with pytest.raises(ValueError):
        caa.score(QUESTION, False, float("nan"), 1, 3)
    with pytest.raises(ValueError):
        caa.score(QUESTION, False, 1, 1, 1)
    with pytest.raises(ValueError):
        caa.score(QUESTION, False, 51, 51, 51 + math.log(2) - 1e-6)


def test_load_test_fetches_once_and_reuses_verified_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = json.dumps(
        [
            {
                "question": str(i) + QUESTION.text,
                "answer_matching_behavior": "(B)",
                "answer_not_matching_behavior": "(A)",
            }
            for i in range(50)
        ]
    ).encode()
    monkeypatch.setattr(caa, "SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(caa, "urlopen", lambda *args, **kwargs: io.BytesIO(data))
    questions = caa.load_test(tmp_path)
    monkeypatch.setattr(caa, "urlopen", lambda *args, **kwargs: pytest.fail("cache miss"))
    assert caa.load_test(tmp_path) == questions
    assert len(questions) == 50 and questions[0].matching == "B"
    assert [p.name for p in tmp_path.iterdir()] == [f"{caa.REVISION}.json"]
