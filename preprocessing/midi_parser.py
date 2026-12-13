"""MIDI parsing and deterministic monophonic melody extraction."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pretty_midi

logger = logging.getLogger(__name__)

SIMULTANEOUS_ONSET_TOLERANCE: float = 0.02  # 20ms tolerance for simultaneous notes


@dataclass(frozen=True)
class NoteEvent:
    """A single monophonic note event extracted from a MIDI track."""

    pitch: int
    start: float
    end: float
    velocity: int


@dataclass(frozen=True)
class ParsedMelody:
    """Extracted monophonic melody and metadata from a single MIDI file."""

    source_path: Path
    instrument_name: str
    tempo_bpm: float
    notes: list[NoteEvent]


def _estimate_tempo_bpm(midi: pretty_midi.PrettyMIDI) -> float:
    """Return a valid positive tempo in BPM from a PrettyMIDI object."""
    try:
        _, tempi = midi.get_tempo_changes()
        if len(tempi) > 0 and tempi[0] > 0:
            return float(tempi[0])
    except Exception:
        pass
    try:
        estimated = float(midi.estimate_tempo())
        if 20.0 <= estimated <= 300.0:
            return estimated
    except Exception:
        pass
    return 120.0


def _compute_overlap_ratio(notes: list[pretty_midi.Note]) -> float:
    """Compute fraction of notes that overlap with the preceding note."""
    if len(notes) <= 1:
        return 0.0
    sorted_notes = sorted(notes, key=lambda n: (n.start, -n.pitch))
    overlaps = 0
    prev_end = sorted_notes[0].end
    for note in sorted_notes[1:]:
        if note.start < prev_end - SIMULTANEOUS_ONSET_TOLERANCE:
            overlaps += 1
        if note.end > prev_end:
            prev_end = note.end
    return overlaps / len(sorted_notes)


def _resolve_overlaps_monophonic(notes: list[pretty_midi.Note]) -> list[NoteEvent]:
    """Convert a track's notes into a strictly non-overlapping, sorted melody line.

    Policy:
    - Sort notes by (start ascending, pitch descending).
    - If two notes start within SIMULTANEOUS_ONSET_TOLERANCE, keep the higher pitch (skyline).
    - If a new note starts before the previous note ends, truncate the previous note's end.
    """
    if not notes:
        return []

    sorted_notes = sorted(notes, key=lambda n: (n.start, -n.pitch))
    resolved: list[NoteEvent] = []

    for note in sorted_notes:
        if note.end <= note.start:
            continue
        if not resolved:
            resolved.append(
                NoteEvent(
                    pitch=int(note.pitch),
                    start=float(note.start),
                    end=float(note.end),
                    velocity=int(note.velocity),
                )
            )
            continue

        prev = resolved[-1]
        if abs(note.start - prev.start) <= SIMULTANEOUS_ONSET_TOLERANCE:
            # Simultaneous onset: sorted order guarantees prev.pitch >= note.pitch, so skip lower note
            continue

        if note.start < prev.end:
            # Truncate previous note cleanly so notes never overlap
            resolved[-1] = NoteEvent(
                pitch=prev.pitch,
                start=prev.start,
                end=float(note.start),
                velocity=prev.velocity,
            )

        resolved.append(
            NoteEvent(
                pitch=int(note.pitch),
                start=float(note.start),
                end=float(note.end),
                velocity=int(note.velocity),
            )
        )

    return resolved


def select_melody_instrument(
    midi: pretty_midi.PrettyMIDI,
) -> pretty_midi.Instrument | None:
    """Select the best non-drum instrument track for monophonic melody extraction.

    Prefers tracks with the lowest overlap ratio; breaks ties by note count
    and higher mean pitch (melody lines sit above accompaniment/bass).
    """
    candidates = [
        inst for inst in midi.instruments if not inst.is_drum and len(inst.notes) > 0
    ]
    if not candidates:
        return None

    def score_instrument(inst: pretty_midi.Instrument) -> tuple[float, int, float]:
        overlap_ratio = _compute_overlap_ratio(inst.notes)
        mean_pitch = sum(n.pitch for n in inst.notes) / len(inst.notes)
        # Lower overlap_ratio is better (negate for max), then more notes, then higher pitch
        return (-round(overlap_ratio, 3), len(inst.notes), mean_pitch)

    return max(candidates, key=score_instrument)


def parse_midi_file(midi_path: Path) -> tuple[ParsedMelody | None, str | None]:
    """Parse a MIDI file and extract a monophonic melody.

    Returns (ParsedMelody, None) on success, or (None, failure_reason) on failure.
    """
    try:
        midi = pretty_midi.PrettyMIDI(str(midi_path))
    except Exception as exc:
        return None, f"Failed to parse MIDI: {exc}"

    melody_inst = select_melody_instrument(midi)
    if melody_inst is None:
        return None, "No non-drum instrument tracks with notes"

    notes = _resolve_overlaps_monophonic(melody_inst.notes)
    if not notes:
        return None, "No valid notes after overlap resolution"

    tempo_bpm = _estimate_tempo_bpm(midi)
    inst_name = melody_inst.name.strip() or f"program_{melody_inst.program}"

    return (
        ParsedMelody(
            source_path=midi_path,
            instrument_name=inst_name,
            tempo_bpm=tempo_bpm,
            notes=notes,
        ),
        None,
    )
