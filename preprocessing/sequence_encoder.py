"""Numerical token encoding, mapping persistence, and sliding-window generation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from config import (
    BEATS_PER_STEP,
    MAX_CONSECUTIVE_RESTS,
    MAX_PITCH,
    MIN_PITCH,
    NOTE_MAPPING_PATH,
    REST_TOKEN_ID,
    REST_TOKEN_NAME,
    SEQUENCE_LENGTH,
    VOCAB_SIZE,
)
from preprocessing.midi_parser import ParsedMelody

logger = logging.getLogger(__name__)


def create_note_mapping(
    min_pitch: int = MIN_PITCH,
    max_pitch: int = MAX_PITCH,
    rest_token_name: str = REST_TOKEN_NAME,
) -> dict[str, Any]:
    """Create deterministic bidirectional mapping for MIDI pitches and REST token."""
    pitch_to_id: dict[str, int] = {}
    id_to_token: dict[str, str | int] = {}

    for idx, pitch in enumerate(range(min_pitch, max_pitch + 1)):
        pitch_to_id[str(pitch)] = idx
        id_to_token[str(idx)] = pitch

    rest_id = max_pitch - min_pitch + 1
    pitch_to_id[rest_token_name] = rest_id
    id_to_token[str(rest_id)] = rest_token_name

    return {
        "min_pitch": min_pitch,
        "max_pitch": max_pitch,
        "rest_token_name": rest_token_name,
        "rest_token_id": rest_id,
        "vocab_size": rest_id + 1,
        "token_to_id": pitch_to_id,
        "id_to_token": id_to_token,
    }


def save_note_mapping(
    mapping: dict[str, Any], path: Path = NOTE_MAPPING_PATH
) -> Path:
    """Persist the token mapping to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(mapping, fh, indent=2)
    logger.info("Saved note mapping (vocab_size=%d) to %s", mapping["vocab_size"], path)
    return path


def load_note_mapping(path: Path = NOTE_MAPPING_PATH) -> dict[str, Any]:
    """Load the persisted token mapping from JSON."""
    if not path.exists():
        raise FileNotFoundError(f"Note mapping file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def encode_melody_to_tokens(
    melody: ParsedMelody,
    mapping: dict[str, Any],
    beats_per_step: float = BEATS_PER_STEP,
    max_consecutive_rests: int = MAX_CONSECUTIVE_RESTS,
) -> tuple[list[int], int]:
    """Encode a ParsedMelody into token IDs, inserting RESTs for rhythmic gaps.

    Quantization policy:
    - Time step = (60.0 / tempo_bpm) * beats_per_step (default: half-beat / eighth-note grid).
    - Silence gaps between consecutive notes (next.start - prev.end) >= 1 time step
      insert round(gap / step_seconds) REST tokens, capped at max_consecutive_rests.
    - Pitches outside [min_pitch, max_pitch] are excluded (not clamped) and counted.

    Returns (token_ids, excluded_pitch_count).
    """
    token_to_id: dict[str, int] = mapping["token_to_id"]
    rest_id: int = int(mapping["rest_token_id"])
    step_seconds = (60.0 / max(melody.tempo_bpm, 1.0)) * beats_per_step

    tokens: list[int] = []
    excluded_count = 0
    prev_end: float | None = None

    for note in melody.notes:
        pitch_key = str(note.pitch)
        if pitch_key not in token_to_id:
            excluded_count += 1
            continue

        if prev_end is not None:
            gap = note.start - prev_end
            if gap >= step_seconds:
                num_rests = min(round(gap / step_seconds), max_consecutive_rests)
                tokens.extend([rest_id] * num_rests)

        tokens.append(token_to_id[pitch_key])
        prev_end = note.end

    return tokens, excluded_count


def decode_tokens(
    token_ids: list[int],
    mapping: dict[str, Any],
) -> list[int | str]:
    """Decode a list of token IDs back into MIDI pitch ints and REST strings."""
    id_to_token: dict[str, str | int] = mapping["id_to_token"]
    decoded: list[int | str] = []
    for tid in token_ids:
        key = str(int(tid))
        if key not in id_to_token:
            raise ValueError(f"Unknown token ID: {tid}")
        val = id_to_token[key]
        decoded.append(int(val) if isinstance(val, int) or str(val).isdigit() else str(val))
    return decoded


def create_sliding_windows(
    token_sequences: list[list[int]],
    sequence_length: int = SEQUENCE_LENGTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) sliding-window arrays without ever crossing file boundaries."""
    inputs: list[list[int]] = []
    targets: list[int] = []

    for seq in token_sequences:
        if len(seq) <= sequence_length:
            continue
        for idx in range(len(seq) - sequence_length):
            inputs.append(seq[idx : idx + sequence_length])
            targets.append(seq[idx + sequence_length])

    if not inputs:
        return (
            np.empty((0, sequence_length), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
        )

    return np.asarray(inputs, dtype=np.int32), np.asarray(targets, dtype=np.int32)
