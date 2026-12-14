"""Musical quality evaluation for generated compositions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from harmony.chord_generator import ChordEvent, get_scale_pitch_classes
from harmony.harmony_validator import find_active_chord, is_pitch_harmonically_compatible


@dataclass(frozen=True)
class QualityReport:
    """Structured musical quality evaluation result."""

    passed: bool
    audible_note_count: int
    unique_pitches: int
    harmonic_compatibility_ratio: float
    max_consecutive_repetition: int
    note_density: float
    details: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_musical_quality(
    melody_events: list[dict[str, Any]],
    chord_events: list[ChordEvent],
    suggested_key: str,
    min_harmonic_ratio: float = 0.50,
    max_repetition: int = 12,
) -> QualityReport:
    """Evaluate harmonic compatibility, repetition, and density of a generated melody."""
    audible = [ev for ev in melody_events if not ev.get("is_rest") and ev.get("pitch") is not None]
    if not audible:
        return QualityReport(
            passed=False,
            audible_note_count=0,
            unique_pitches=0,
            harmonic_compatibility_ratio=0.0,
            max_consecutive_repetition=0,
            note_density=0.0,
            details="Melody contains zero audible notes.",
        )

    scale_pcs = get_scale_pitch_classes(suggested_key)
    compatible = 0
    pitches: list[int] = []
    for ev in audible:
        p = int(ev["pitch"])
        pitches.append(p)
        chord = find_active_chord(int(ev.get("start_step", 0)), chord_events)
        if is_pitch_harmonically_compatible(p, chord, scale_pcs):
            compatible += 1

    harm_ratio = compatible / len(audible)
    density = len(audible) / max(1, len(melody_events))

    max_run = 1
    cur_run = 1
    for prev, curr in zip(pitches, pitches[1:]):
        if curr == prev:
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 1

    unique_pitches = len(set(pitches))
    passed = (
        harm_ratio >= min_harmonic_ratio
        and max_run <= max_repetition
        and unique_pitches >= 2
    )
    details = (
        "Passed musical quality checks."
        if passed
        else f"Quality check failed (harmonic={harm_ratio:.2f}, max_rep={max_run}, unique={unique_pitches})."
    )

    return QualityReport(
        passed=passed,
        audible_note_count=len(audible),
        unique_pitches=unique_pitches,
        harmonic_compatibility_ratio=round(harm_ratio, 4),
        max_consecutive_repetition=max_run,
        note_density=round(density, 4),
        details=details,
    )
