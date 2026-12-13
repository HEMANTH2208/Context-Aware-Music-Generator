"""MIDI export and note-event conversion for generated token sequences."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pretty_midi

from config import (
    BEATS_PER_STEP,
    DEFAULT_TEMPO,
    DEFAULT_VELOCITY,
    NOTE_DURATION_RATIO,
    OUTPUTS_DIR,
)

logger = logging.getLogger(__name__)


def tokens_to_note_events(
    token_ids: list[int],
    mapping: dict[str, Any],
    tempo_bpm: int = DEFAULT_TEMPO,
    beats_per_step: float = BEATS_PER_STEP,
    duration_ratio: float = NOTE_DURATION_RATIO,
    velocity: int = DEFAULT_VELOCITY,
) -> list[dict[str, Any]]:
    """Convert generated token IDs into timed note and REST event dictionaries."""
    if tempo_bpm <= 0:
        raise ValueError(f"Tempo must be positive, got {tempo_bpm}.")

    id_to_token: dict[str, str | int] = mapping["id_to_token"]
    rest_token_id = int(mapping["rest_token_id"])
    step_seconds = (60.0 / float(tempo_bpm)) * beats_per_step
    note_duration = step_seconds * duration_ratio

    events: list[dict[str, Any]] = []
    current_time = 0.0

    for tid in token_ids:
        tid_int = int(tid)
        key = str(tid_int)
        if key not in id_to_token:
            raise ValueError(f"Unknown token ID during MIDI export: {tid_int}")

        if tid_int == rest_token_id:
            events.append(
                {
                    "pitch": None,
                    "note_name": "REST",
                    "start_time": round(current_time, 4),
                    "duration": round(step_seconds, 4),
                    "velocity": 0,
                    "is_rest": True,
                }
            )
        else:
            pitch = int(id_to_token[key])
            events.append(
                {
                    "pitch": pitch,
                    "note_name": pretty_midi.note_number_to_name(pitch),
                    "start_time": round(current_time, 4),
                    "duration": round(note_duration, 4),
                    "velocity": velocity,
                    "is_rest": False,
                }
            )

        current_time += step_seconds

    return events


def export_tokens_to_midi(
    token_ids: list[int],
    mapping: dict[str, Any],
    tempo_bpm: int = DEFAULT_TEMPO,
    output_dir: Path = OUTPUTS_DIR,
    filename: str | None = None,
    beats_per_step: float = BEATS_PER_STEP,
    duration_ratio: float = NOTE_DURATION_RATIO,
    velocity: int = DEFAULT_VELOCITY,
) -> tuple[Path, list[dict[str, Any]]]:
    """Export token IDs to a verified MIDI file and return (file_path, note_events)."""
    if not token_ids:
        raise ValueError("Cannot export an empty token sequence to MIDI.")

    events = tokens_to_note_events(
        token_ids=token_ids,
        mapping=mapping,
        tempo_bpm=tempo_bpm,
        beats_per_step=beats_per_step,
        duration_ratio=duration_ratio,
        velocity=velocity,
    )

    midi = pretty_midi.PrettyMIDI(initial_tempo=float(tempo_bpm))
    instrument = pretty_midi.Instrument(program=0, name="AI Melody")

    for ev in events:
        if ev["is_rest"]:
            continue
        start = float(ev["start_time"])
        end = start + float(ev["duration"])
        instrument.notes.append(
            pretty_midi.Note(
                velocity=int(ev["velocity"]),
                pitch=int(ev["pitch"]),
                start=start,
                end=end,
            )
        )

    midi.instruments.append(instrument)

    output_dir.mkdir(parents=True, exist_ok=True)
    if filename is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_id = uuid.uuid4().hex[:8]
        filename = f"melody_{stamp}_{short_id}.mid"

    output_path = output_dir / filename
    midi.write(str(output_path))

    # Reopen and verify exported MIDI integrity
    reopened = pretty_midi.PrettyMIDI(str(output_path))
    if not reopened.instruments:
        raise RuntimeError(f"Exported MIDI file has no instruments: {output_path}")

    expected_notes = sum(1 for ev in events if not ev["is_rest"])
    actual_notes = sum(len(inst.notes) for inst in reopened.instruments)
    if actual_notes != expected_notes:
        raise RuntimeError(
            f"MIDI verification mismatch: expected {expected_notes} notes, found {actual_notes}."
        )

    logger.info(
        "Exported verified MIDI (%d audible notes, %d total tokens, %d BPM) -> %s",
        actual_notes,
        len(events),
        tempo_bpm,
        output_path,
    )
    return output_path, events
