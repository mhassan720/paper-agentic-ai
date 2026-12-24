"""Training objectives; skipped when PyTorch is not installed."""

import pytest

torch = pytest.importorskip("torch")

from hiervulex.training.losses import DigitTerm, DigitVocabulary, Objective, expected_score  # noqa: E402
from hiervulex.training.targets import Completion  # noqa: E402


class Vocabulary:
    """Token table with single digits, two-digit groups and a digit-free token."""

    def get_vocab(self):
        table = {**{str(i): i for i in range(10)}, **{f"{i:02d}": 10 + i for i in range(100)}}
        return {**table, "{": 110, "Ġ1": 111, "x7": 112}


def test_digit_groups():
    digits = DigitVocabulary(Vocabulary())
    ids, values, length = digits.candidates(13, integer_part=False)
    assert length == 2 and len(ids) == 100 and dict(zip(ids, values))[10 + 42] == 42
    assert sorted(digits.candidates(1, integer_part=True)[1]) == [0, 1]
    with pytest.raises(ValueError):
        digits.candidates(110, integer_part=False)


def test_expected_score_is_the_mean_of_the_token_distribution():
    logits = torch.full((2, 120), -50.0)
    logits[0, 0] = 5.0                                    # integer part 0
    logits[1, 10 + 40] = logits[1, 10 + 60] = 5.0         # .40 and .60 with equal probability
    digits = DigitVocabulary(Vocabulary())
    terms = []
    for position, (token, integer, scale) in enumerate(((0, True, 1.0), (50, False, 0.01))):
        ids, values, _ = digits.candidates(token, integer)
        terms.append(DigitTerm(position, torch.tensor(ids), torch.tensor(values, dtype=torch.float32) * scale))
    assert float(expected_score(logits, terms, 0)) == pytest.approx(0.5, abs=1e-4)


def test_coefficients_of_the_equations(params):
    t = params.training
    va, ca = (Objective.for_agent(f"{name}_agent", t) for name in ("vulnerability", "contextual"))
    assert va.squared_error == {"risk_score": t.alpha_va} and va.cross_entropy == {"reasoning": 1 - t.alpha_va}
    assert ca.squared_error == {"exposure_score": t.beta_ca, "regression_risk": 1 - t.beta_ca}


def test_completion_spans():
    completion = Completion()
    completion.add_score("risk_score", 0.4567, 2, supervised=True)
    completion.add_text("reasoning", "maps to T1190", label="T1190")
    completion.close()
    start, end, target = completion.numbers["risk_score"]
    assert completion.text[start:end] == "0.46" and target == 0.4567
    assert completion.text[slice(*completion.labels["reasoning"])] == "T1190"
    import json
    assert json.loads(completion.text) == {"risk_score": 0.46, "reasoning": "maps to T1190"}
