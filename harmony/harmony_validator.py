"""Harmonic compatibility checks and chord-aware probability conditioning."""

from __future__ import annotations

from typing import Any

import numpy as np

from harmony.chord_generator import ChordEvent


def find_active_chord(step: int, chord_events: list[ChordEvent]) -> ChordEvent | None:
    """Return the ChordEvent active at the given rhythmic step."""
    for chord in chord_events:
        if chord.start_step <= step < chord.start_step + chord.duration_steps:
            return chord
    return chord_events[-1] if chord_events else None


def is_pitch_harmonically_compatible(
    pitch: int,
    chord_event: ChordEvent | None,
    scale_pitch_classes: set[int],
) -> bool:
    """Check whether a MIDI pitch belongs to the active chord or key scale."""
    pc = pitch % 12
    if chord_event is not None and pc in chord_event.pitch_classes:
        return True
    return pc in scale_pitch_classes


def apply_harmonic_bias(
    probabilities: np.ndarray,
    chord_event: ChordEvent | None,
    scale_pitch_classes: set[int],
    mapping: dict[str, Any],
    pitch_range: tuple[int, int],
    note_density: float = 0.75,
) -> np.ndarray:
    """Reweight next-token probabilities for harmonic compatibility and pitch range.

    - Preserves REST probability scaled gently by (1 - note_density).
    - Masks pitches outside the context's pitch_range.
    - Boosts active chord tones (1.8x) and scale tones (1.25x) while keeping
      small non-zero probability for passing tones so melodies remain expressive.
    """
    probs = np.asarray(probabilities, dtype=np.float64).copy()
    id_to_token: dict[str, str | int] = mapping["id_to_token"]
    rest_id = int(mapping["rest_token_id"])
    low_p, high_p = pitch_range
    chord_pcs = set(chord_event.pitch_classes) if chord_event is not None else set()

    for tid in range(len(probs)):
        if tid == rest_id:
            rest_scale = max(0.35, min(1.8, (1.0 - note_density) * 3.0))
            probs[tid] *= rest_scale
            continue

        val = id_to_token.get(str(tid))
        if val is None or not str(val).isdigit():
            continue
        pitch = int(val)
        if pitch < low_p or pitch > high_p:
            probs[tid] *= 0.05
            continue

        pc = pitch % 12
        if pc in chord_pcs:
            probs[tid] *= 1.85
        elif pc in scale_pitch_classes:
            probs[tid] *= 1.25
        else:
            probs[tid] *= 0.40

    total = float(np.sum(probs))
    if total <= 0.0 or not np.isfinite(total):
        return np.asarray(probabilities, dtype=np.float64)
    return probs / total


def snap_melody_to_chords(
    melody_events: list[dict[str, Any]],
    chord_events: list[ChordEvent],
    scale_pitch_classes: set[int],
) -> list[dict[str, Any]]:
    """Adjust existing melody notes to fit a regenerated chord progression when needed."""
    import pretty_midi

    adjusted: list[dict[str, Any]] = []
    for ev in melody_events:
        ev_copy = dict(ev)
        if ev_copy.get("is_rest") or ev_copy.get("pitch") is None:
            adjusted.append(ev_copy)
            continue

        step = int(ev_copy.get("start_step", 0))
        chord = find_active_chord(step, chord_events)
        pitch = int(ev_copy["pitch"])
        if not is_pitch_harmonically_compatible(pitch, chord, scale_pitch_classes) and chord:
            # Shift by +/- 1 or 2 semitones to the nearest chord tone
            best_pitch = min(
                range(pitch - 3, pitch + 4),
                key=lambda candidate: (
                    0 if (candidate % 12) in chord.pitch_classes else 10,
                    abs(candidate - pitch),
                ),
            )
            ev_copy["pitch"] = best_pitch
            ev_copy["note_name"] = pretty_midi.note_number_to_name(best_pitch)
        adjusted.append(ev_copy)
    return adjusted
