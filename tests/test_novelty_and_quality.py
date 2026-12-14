"""Tests for novelty evaluation and musical quality checks."""

from __future__ import annotations

from context.context_mapper import map_context_to_music
from evaluation.novelty_evaluator import evaluate_novelty
from evaluation.quality_evaluator import evaluate_musical_quality
from harmony.chord_generator import generate_chord_progression


def test_novelty_detects_duplicates_and_passes_original() -> None:
    ref = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76]
    dup_report = evaluate_novelty(ref, reference_pitches=ref)
    assert dup_report.passed is False
    assert dup_report.exact_duplicate_detected is True

    novel = [72, 67, 64, 60, 65, 69, 71, 62, 74, 67]
    ok_report = evaluate_novelty(novel, reference_pitches=ref)
    assert ok_report.passed is True
    assert ok_report.novelty_score > 0.5


def test_musical_quality_checks() -> None:
    plan = map_context_to_music(genre="Folk", mood="Happy", tempo=120, duration_seconds=12)
    chords = generate_chord_progression(plan, seed=42)
    good_melody = [
        {"pitch": 60, "start_step": 0, "is_rest": False},
        {"pitch": 64, "start_step": 1, "is_rest": False},
        {"pitch": 67, "start_step": 2, "is_rest": False},
        {"pitch": 65, "start_step": 3, "is_rest": False},
    ]
    report = evaluate_musical_quality(good_melody, chords, plan.suggested_key)
    assert report.passed is True
    assert report.harmonic_compatibility_ratio >= 0.75

    empty_report = evaluate_musical_quality([], chords, plan.suggested_key)
    assert empty_report.passed is False
