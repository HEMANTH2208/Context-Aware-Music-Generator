"""Numerical conditioning feature encoder for the Conditional LSTM."""

from __future__ import annotations

import numpy as np

from config import MAX_TEMPO, MIN_TEMPO
from context.context_mapper import SUPPORTED_GENRES, SUPPORTED_MOODS

GENRE_TO_ID: dict[str, int] = {g: idx for idx, g in enumerate(SUPPORTED_GENRES)}
MOOD_TO_ID: dict[str, int] = {m: idx for idx, m in enumerate(SUPPORTED_MOODS)}

ENERGY_TO_FLOAT: dict[str, float] = {
    "Low": 0.0,
    "Medium": 0.5,
    "High": 1.0,
}

# 12 pitch classes x 3 qualities (maj, min, dim) + 1 NONE token = 37 chord tokens
PITCH_CLASS_NAMES: tuple[str, ...] = (
    "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"
)
CHORD_QUALITIES: tuple[str, ...] = ("maj", "min", "dim")

CHORD_VOCAB: dict[str, int] = {}
for pc_idx, pc_name in enumerate(PITCH_CLASS_NAMES):
    for q_idx, quality in enumerate(CHORD_QUALITIES):
        CHORD_VOCAB[f"{pc_name}:{quality}"] = pc_idx * len(CHORD_QUALITIES) + q_idx

CHORD_NONE_ID: int = len(CHORD_VOCAB)  # 36
CHORD_VOCAB["NONE"] = CHORD_NONE_ID
CHORD_VOCAB_SIZE: int = len(CHORD_VOCAB)  # 37

ENHARMONIC_MAP: dict[str, str] = {
    "Db": "C#",
    "D#": "Eb",
    "Gb": "F#",
    "G#": "Ab",
    "A#": "Bb",
}


def encode_genre(genre: str) -> int:
    """Convert genre name to integer ID (defaults to Folk=0 if unknown)."""
    return GENRE_TO_ID.get(genre, 0)


def encode_mood(mood: str) -> int:
    """Convert mood name to integer ID (defaults to Calm=2 if unknown)."""
    return MOOD_TO_ID.get(mood, 2)


def encode_energy(energy: str) -> float:
    """Convert energy level ('Low'|'Medium'|'High') to normalized [0.0, 1.0]."""
    return ENERGY_TO_FLOAT.get(energy, 0.5)


def normalize_tempo(tempo_bpm: float) -> float:
    """Normalize tempo BPM into [0.0, 1.0] using configured bounds."""
    clamped = max(float(MIN_TEMPO), min(float(MAX_TEMPO), float(tempo_bpm)))
    return (clamped - MIN_TEMPO) / float(MAX_TEMPO - MIN_TEMPO)


def encode_chord_symbol(root_name: str, quality: str = "maj") -> int:
    """Encode a chord root + quality ('maj'|'min'|'dim') into a chord token ID."""
    root = ENHARMONIC_MAP.get(root_name, root_name)
    q_norm = quality.lower()
    if q_norm.startswith("min") or q_norm == "m":
        q_key = "min"
    elif q_norm.startswith("dim"):
        q_key = "dim"
    else:
        q_key = "maj"
    return CHORD_VOCAB.get(f"{root}:{q_key}", CHORD_NONE_ID)


def build_condition_inputs(
    genre: str,
    mood: str,
    energy: str,
    tempo_bpm: float,
    chord_id: int = CHORD_NONE_ID,
    batch_size: int = 1,
) -> dict[str, np.ndarray]:
    """Build batched NumPy arrays matching Conditional LSTM input signatures."""
    g_arr = np.full((batch_size, 1), encode_genre(genre), dtype=np.int32)
    m_arr = np.full((batch_size, 1), encode_mood(mood), dtype=np.int32)
    c_arr = np.full((batch_size, 1), int(chord_id), dtype=np.int32)
    num_arr = np.tile(
        np.asarray([[encode_energy(energy), normalize_tempo(tempo_bpm)]], dtype=np.float32),
        (batch_size, 1),
    )
    return {
        "genre_input": g_arr,
        "mood_input": m_arr,
        "chord_input": c_arr,
        "numeric_input": num_arr,
    }
