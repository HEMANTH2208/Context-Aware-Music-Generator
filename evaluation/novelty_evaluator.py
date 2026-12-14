"""Novelty evaluation comparing generated melodies against reference and training sequences."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


def _ngrams(seq: list[int], n: int) -> set[tuple[int, ...]]:
    if len(seq) < n:
        return set()
    return {tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)}


def _lcs_length(a: list[int], b: list[int]) -> int:
    """Compute Longest Common Subsequence length (bounded for efficiency)."""
    a_sub = a[:120]
    b_sub = b[:120]
    if not a_sub or not b_sub:
        return 0
    dp = [0] * (len(b_sub) + 1)
    for x in a_sub:
        prev = 0
        for j, y in enumerate(b_sub, start=1):
            temp = dp[j]
            if x == y:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[-1]


@dataclass(frozen=True)
class NoveltyReport:
    """Structured novelty evaluation result."""

    passed: bool
    exact_duplicate_detected: bool
    max_ngram_overlap: float
    max_lcs_ratio: float
    novelty_score: float
    threshold_ngram: float
    threshold_lcs: float
    details: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_novelty(
    generated_pitches: list[int],
    reference_pitches: list[int] | None = None,
    training_sequences: list[list[int]] | None = None,
    ngram_size: int = 4,
    max_allowed_ngram_overlap: float = 0.55,
    max_allowed_lcs_ratio: float = 0.55,
) -> NoveltyReport:
    """Evaluate novelty of generated pitches against reference and training corpora."""
    if not generated_pitches:
        return NoveltyReport(
            passed=False,
            exact_duplicate_detected=False,
            max_ngram_overlap=1.0,
            max_lcs_ratio=1.0,
            novelty_score=0.0,
            threshold_ngram=max_allowed_ngram_overlap,
            threshold_lcs=max_allowed_lcs_ratio,
            details="Generated pitch sequence is empty.",
        )

    corpora: list[list[int]] = []
    if reference_pitches:
        corpora.append(reference_pitches)
    if training_sequences:
        corpora.extend(seq for seq in training_sequences if seq)

    if not corpora:
        return NoveltyReport(
            passed=True,
            exact_duplicate_detected=False,
            max_ngram_overlap=0.0,
            max_lcs_ratio=0.0,
            novelty_score=1.0,
            threshold_ngram=max_allowed_ngram_overlap,
            threshold_lcs=max_allowed_lcs_ratio,
            details="No comparison corpus provided; novelty checks skipped.",
        )

    gen_ngrams = _ngrams(generated_pitches, ngram_size)
    max_overlap = 0.0
    max_lcs = 0.0
    exact_dup = False

    for corpus in corpora:
        if len(generated_pitches) >= 8 and generated_pitches == corpus[: len(generated_pitches)]:
            exact_dup = True

        if gen_ngrams:
            corp_ngrams = _ngrams(corpus, ngram_size)
            overlap = len(gen_ngrams & corp_ngrams) / len(gen_ngrams)
            max_overlap = max(max_overlap, overlap)

        lcs_len = _lcs_length(generated_pitches, corpus)
        lcs_ratio = lcs_len / max(1, min(len(generated_pitches), 120))
        max_lcs = max(max_lcs, lcs_ratio)

    passed = (
        not exact_dup
        and max_overlap <= max_allowed_ngram_overlap
        and max_lcs <= max_allowed_lcs_ratio
    )
    novelty_score = round(max(0.0, 1.0 - 0.5 * (max_overlap + max_lcs)), 4)
    details = (
        "Passed novelty thresholds."
        if passed
        else f"Overlap exceeded threshold (exact={exact_dup}, ngram={max_overlap:.2f}, lcs={max_lcs:.2f})."
    )

    return NoveltyReport(
        passed=passed,
        exact_duplicate_detected=exact_dup,
        max_ngram_overlap=round(max_overlap, 4),
        max_lcs_ratio=round(max_lcs, 4),
        novelty_score=novelty_score,
        threshold_ngram=max_allowed_ngram_overlap,
        threshold_lcs=max_allowed_lcs_ratio,
        details=details,
    )
