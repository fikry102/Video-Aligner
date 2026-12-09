# Copyright 2025 The HuggingFace Team.
# SPDX-License-Identifier: Apache-2.0
"""Task rewards and the two consistency bonuses."""

import math
import re
from collections.abc import Callable, Sequence
from functools import lru_cache


def extract_block(text: str, name: str) -> str:
    matches = re.findall(rf"<{name}>\s*(.*?)\s*</{name}>", text, flags=re.DOTALL)
    return matches[-1].strip() if matches else ""


def format_reward(text: str) -> float:
    return float(re.fullmatch(r"\s*<think>.+?</think>\s*<answer>.+?</answer>\s*", text, re.DOTALL) is not None)


def parse_number(text: str) -> float | None:
    try:
        number = float(text.replace(",", ""))
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def word_error_rate(target: str, prediction: str) -> float:
    reference = target.split()
    candidate = prediction.split()
    row = list(range(len(candidate) + 1))
    for i, expected in enumerate(reference, start=1):
        next_row = [i]
        for j, actual in enumerate(candidate, start=1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (expected != actual)))
        row = next_row
    return row[-1] / max(len(reference), 1)


@lru_cache(maxsize=1)
def _rouge_scorer():
    from rouge_score import rouge_scorer

    return rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def answer_reward(completion: str, solution: str, question_type: str) -> float:
    predicted = extract_block(completion, "answer")
    target = extract_block(solution, "answer") or solution.strip()
    if not predicted or not target:
        return 0.0
    if question_type == "multiple choice":
        return float(predicted == target)
    if question_type == "OCR":
        return max(0.0, 1 - word_error_rate(target, predicted))
    if question_type == "free-form":
        scores = _rouge_scorer().score(target, predicted)
        return sum(score.fmeasure for score in scores.values()) / len(scores)
    if question_type not in {"numerical", "regression"}:
        raise ValueError(f"Unsupported question type {question_type!r}")
    pred_value, target_value = parse_number(predicted), parse_number(target)
    if pred_value is None or target_value is None:
        return 0.0
    if question_type == "numerical":
        same_format = any(mark in predicted for mark in ".,") == any(mark in target for mark in ".,")
        return float(same_format and round(pred_value, 2) == round(target_value, 2))
    return max(0.0, 1 - abs(pred_value - target_value) / (abs(target_value) + 1e-9))


def consistency_rewards(
    candidates: Sequence[str],
    references: Sequence[str],
    candidate_scores: Sequence[float],
    reference_scores: Sequence[float],
    question_type: str,
    similarity: Callable[[str, str], float],
    *,
    answer_weight: float = 0.3,
    think_weight: float = 0.3,
    answer_ratio: float = 0.8,
    correct_threshold: float = 0.1,
) -> tuple[list[float], list[float]]:
    """Apply the manuscript's group-wise answer and index-wise think bonuses."""
    size = len(candidates)
    if size == 0 or any(len(values) != size for values in (references, candidate_scores, reference_scores)):
        raise ValueError("Candidate, reference, and reward groups must have the same nonzero size")
    if question_type in {"multiple choice", "numerical"}:
        candidate_correct = [score == 1.0 for score in candidate_scores]
        reference_correct = [score == 1.0 for score in reference_scores]
    else:
        candidate_correct = [score > correct_threshold for score in candidate_scores]
        reference_correct = [score > correct_threshold for score in reference_scores]
    answer_gate = sum(candidate_correct) >= answer_ratio * sum(reference_correct)
    answer = [answer_weight * float(correct and answer_gate) for correct in candidate_correct]
    think = [0.0] * size
    if think_weight:
        for index, (reference, candidate) in enumerate(zip(references, candidates)):
            if not (candidate_correct[index] and reference_correct[index]):
                continue
            first = extract_block(reference, "think")
            second = extract_block(candidate, "think")
            if first and second and extract_block(candidate, "answer") and extract_block(reference, "answer"):
                think[index] = think_weight * similarity(first, second)
    return answer, think
