"""Training objectives of the three agents (Equations 15, 17 and 19).

The agents write their scores as text, so the predicted score has to be read from the
token distribution to be differentiable. With the answer teacher-forced, every digit token
of a score contributes the expectation of its value under the model's distribution over
digit tokens of the same length; the sum is the predicted score that enters the squared
error. The cross-entropy of a class (technique, action, control category) is the negative
log-likelihood of its name, which is the probability the model assigns to that class.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F

_DIGITS = re.compile(r"^([^0-9]*)([0-9]+)$")


class DigitVocabulary:
    """Groups the digit tokens of a tokenizer by prefix and length."""

    def __init__(self, tokenizer) -> None:
        self.groups: dict[tuple[str, int], tuple[list[int], list[int]]] = {}
        self.pieces: dict[int, tuple[str, str]] = {}
        for piece, identifier in tokenizer.get_vocab().items():
            match = _DIGITS.match(piece) if piece.isascii() or piece[0] in "Ġ▁" else None
            if not match or len(match.group(1)) > 1:
                continue
            prefix, digits = match.groups()
            self.pieces[identifier] = prefix, digits
            ids, values = self.groups.setdefault((prefix, len(digits)), ([], []))
            ids.append(identifier)
            values.append(int(digits))

    def candidates(self, token: int, integer_part: bool) -> tuple[list[int], list[int], int]:
        """Alternatives of a digit token, their integer values and the number of digits."""
        if token not in self.pieces:
            raise ValueError("the tokenizer merges digits with other characters inside a score; "
                             "expected-value supervision needs separate digit tokens")
        prefix, digits = self.pieces[token]
        ids, values = self.groups[prefix, len(digits)]
        if integer_part:                              # scores are bounded to [0, 1]
            kept = [(i, v) for i, v in zip(ids, values) if v <= 1]
            ids, values = [i for i, _ in kept], [v for _, v in kept]
        return ids, values, len(digits)


@dataclass
class DigitTerm:
    position: int                 # index of the digit token in the sequence
    ids: torch.Tensor
    values: torch.Tensor          # contribution of each candidate to the score


@dataclass
class Encoded:
    """Tokenised training instance."""

    input_ids: list[int]
    completion_start: int
    numbers: dict[str, tuple[list[DigitTerm], float]]
    labels: dict[str, list[int]]  # token positions of each class name
    weight: float


def encode(example, tokenizer, digits: DigitVocabulary, max_length: int) -> Encoded:
    """Tokenise prompt and completion separately so that inference sees the same prompt tokens."""
    from ..agents.backends import token_ids
    prompt = token_ids(tokenizer, example.prompt)
    completion = tokenizer(example.completion.text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = completion["input_ids"], completion["offset_mapping"]
    sequence = prompt + ids + [tokenizer.eos_token_id]
    if len(sequence) > max_length:
        raise ValueError(f"training instance has {len(sequence)} tokens, more than the limit of {max_length}")

    def tokens(start: int, end: int) -> list[int]:
        return [i for i, (a, b) in enumerate(offsets) if a < end and b > start and b > a]

    numbers = {}
    for name, (start, end, target) in example.completion.numbers.items():
        point = example.completion.text.index(".", start, end)
        terms = []
        for i in tokens(start, end):
            a, b = offsets[i]
            shown = example.completion.text[max(a, start):b].strip()
            if shown == ".":
                continue
            integer = b <= point
            candidates, values, length = digits.candidates(ids[i], integer)
            scale = 1.0 if integer else 10.0 ** -(b - point - 1)
            terms.append(DigitTerm(len(prompt) + i, torch.tensor(candidates),
                                   torch.tensor(values, dtype=torch.float32) * scale))
        numbers[name] = terms, target
    labels = {name: [len(prompt) + i for i in tokens(*span)] for name, span in example.completion.labels.items()}
    return Encoded(sequence, len(prompt), numbers, labels, example.weight)


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    items: list[Encoded]


def collate(items: list[Encoded], pad: int) -> Batch:
    width = max(len(i.input_ids) for i in items)
    ids = torch.full((len(items), width), pad)
    mask = torch.zeros_like(ids)
    for row, item in enumerate(items):
        ids[row, :len(item.input_ids)] = torch.tensor(item.input_ids)
        mask[row, :len(item.input_ids)] = 1
    return Batch(ids, mask, items)


@dataclass(frozen=True)
class Objective:
    """Coefficients of the task loss, by field name."""

    squared_error: dict[str, float]
    cross_entropy: dict[str, float]
    completion: float

    @classmethod
    def for_agent(cls, agent: str, training) -> "Objective":
        a, b, c = training.alpha_va, training.beta_ca, training.completion_loss_weight
        return {
            "vulnerability_agent": cls({"risk_score": a}, {"reasoning": 1 - a}, c),                # (15)
            "contextual_agent": cls({"exposure_score": b, "regression_risk": 1 - b}, {}, c),       # (17)
            "supervisor_agent": cls({}, {"action": 1.0, "control_type": 1.0}, c),                  # (19)
            "single_agent": cls({"risk_score": a, "exposure_score": b}, {"reasoning": 1 - a}, c),
        }[agent]


def expected_score(log_probabilities, terms: list[DigitTerm], first: int) -> torch.Tensor:
    """Expected value of a teacher-forced score. Row 0 of the logits predicts token `first`."""
    total = 0.0
    for term in terms:
        row = log_probabilities[term.position - first]
        distribution = torch.softmax(row[term.ids.to(row.device)], dim=-1)
        total = total + (distribution * term.values.to(row.device)).sum()
    return total


def batch_loss(model, batch: Batch, objective: Objective) -> tuple[torch.Tensor, dict[str, float]]:
    """Class-weighted mean of the task loss and the completion loss."""
    device = next(model.parameters()).device
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = core.get_decoder()(input_ids=batch.input_ids.to(device),
                                attention_mask=batch.attention_mask.to(device),
                                use_cache=False).last_hidden_state
    head = core.get_output_embeddings()
    total, weights, parts = 0.0, 0.0, {}
    for row, item in enumerate(batch.items):
        first, end = item.completion_start, len(item.input_ids)
        logits = head(hidden[row, first - 1:end - 1]).float()       # predicts tokens first..end-1
        target = batch.input_ids[row, first:end].to(device)
        nll = F.cross_entropy(logits, target, reduction="none")
        terms = {"completion": objective.completion * nll.mean()}
        for name, coefficient in objective.squared_error.items():
            digits, value = item.numbers[name]
            terms[f"mse_{name}"] = coefficient * (expected_score(logits, digits, first) - value) ** 2
        for name, coefficient in objective.cross_entropy.items():
            positions = torch.tensor(item.labels[name], device=device) - first
            terms[f"ce_{name}"] = coefficient * nll[positions].sum()
        total = total + item.weight * sum(terms.values())
        weights += item.weight
        for name, value in terms.items():
            parts[name] = parts.get(name, 0.0) + item.weight * float(value.detach())
    return total / weights, {name: value / weights for name, value in parts.items()}
