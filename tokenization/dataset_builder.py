"""REMI dataset builder creating composition-split training and validation sequences."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np

from config import (
    PROCESSED_DATASET_DIR,
    RAW_DATASET_DIR,
    SPLIT_RANDOM_SEED,
    ensure_project_directories,
)
from preprocessing.dataset_manager import ensure_dataset
from tokenization.remi_tokenizer import REMITokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

REMI_CONTEXT_LENGTH: int = 512
REMI_TOKENIZER_PATH: Path = Path(__file__).resolve().parent.parent / "artifacts" / "remi_tokenizer.json"
REMI_TRAIN_DATA_PATH: Path = PROCESSED_DATASET_DIR / "remi_train.npz"
REMI_VAL_DATA_PATH: Path = PROCESSED_DATASET_DIR / "remi_val.npz"
REMI_META_PATH: Path = PROCESSED_DATASET_DIR / "remi_metadata.json"


def build_structured_training_example(
    tokenizer: REMITokenizer,
    midi_path: Path,
    rng: random.Random,
    context_length: int = REMI_CONTEXT_LENGTH,
) -> list[int] | None:
    """Create a structured REMI training sequence with honest Folk conditioning.

    Alternates between:
    1. Normal generation: BOS + GENERATION_MODE_NORMAL + GENRE_FOLK + MOOD_CALM + ... + music + EOS
    2. Reference-conditioned continuation/variation: splits the composition into a
       leading reference segment (REFERENCE_START .. REFERENCE_END) and a non-overlapping
       target continuation segment after GENERATE_NEW_COMPOSITION.
    """
    events, tempo_bpm = tokenizer.extract_note_events_from_midi(midi_path)
    if len(events) < 24:
        return None

    # Assign honest Folk conditioning (Nottingham is a folk dataset)
    tempo_bin = min((60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160), key=lambda b: abs(b - tempo_bpm))
    use_ref_example = len(events) >= 48 and rng.random() < 0.5

    if use_ref_example:
        split_idx = max(16, min(len(events) - 16, len(events) // 3))
        ref_events = events[:split_idx]
        target_events = events[split_idx:]
        mode_tok = rng.choice(
            ["GENERATION_MODE_INSPIRED", "GENERATION_MODE_CONTINUATION", "GENERATION_MODE_VARIATION"]
        )
        ref_tokens = tokenizer.notes_to_remi_tokens(ref_events, tempo_bpm=tempo_bpm, max_bars=4)
        # Shift target onsets relative to target start
        target_offset = target_events[0].onset
        shifted_target = [
            type(ev)(
                pitch=ev.pitch,
                onset=max(0.0, ev.onset - target_offset),
                offset=max(0.05, ev.offset - target_offset),
                velocity=ev.velocity,
                track_role=ev.track_role,
                instrument_name=ev.instrument_name,
            )
            for ev in target_events
        ]
        target_tokens = tokenizer.notes_to_remi_tokens(shifted_target, tempo_bpm=tempo_bpm, max_bars=12)
        if not ref_tokens or not target_tokens:
            return None
        prefix = [
            "BOS",
            mode_tok,
            "GENRE_FOLK",
            "MOOD_CALM",
            "ENERGY_MEDIUM",
            f"TEMPO_{tempo_bin}",
            "REFERENCE_START",
            *ref_tokens[:128],
            "REFERENCE_END",
            "GENERATE_NEW_COMPOSITION",
        ]
        full_tokens = prefix + target_tokens + ["EOS"]
    else:
        music_tokens = tokenizer.notes_to_remi_tokens(events, tempo_bpm=tempo_bpm, max_bars=16)
        if not music_tokens:
            return None
        prefix = [
            "BOS",
            "GENERATION_MODE_NORMAL",
            "GENRE_FOLK",
            "MOOD_CALM",
            "ENERGY_MEDIUM",
            f"TEMPO_{tempo_bin}",
            "GENERATE_NEW_COMPOSITION",
        ]
        full_tokens = prefix + music_tokens + ["EOS"]

    ids = tokenizer.encode_tokens(full_tokens)
    if len(ids) < 32:
        return None
    if len(ids) > context_length:
        ids = ids[:context_length]
    else:
        ids = ids + [tokenizer.pad_id] * (context_length - len(ids))
    return ids


def prepare_remi_dataset(
    raw_dir: Path = RAW_DATASET_DIR,
    tokenizer_path: Path = REMI_TOKENIZER_PATH,
    train_path: Path = REMI_TRAIN_DATA_PATH,
    val_path: Path = REMI_VAL_DATA_PATH,
    meta_path: Path = REMI_META_PATH,
    context_length: int = REMI_CONTEXT_LENGTH,
    max_files: int | None = None,
) -> dict[str, Any]:
    """Tokenize Nottingham MIDI files into composition-split REMI training/validation arrays."""
    ensure_project_directories()
    midi_files = ensure_dataset(dataset_dir=raw_dir)
    if max_files is not None:
        midi_files = midi_files[:max_files]

    rng = random.Random(SPLIT_RANDOM_SEED)
    shuffled = list(midi_files)
    rng.shuffle(shuffled)

    split_idx = max(1, int(len(shuffled) * 0.9))
    train_files = shuffled[:split_idx]
    val_files = shuffled[split_idx:]

    tokenizer = REMITokenizer()
    tokenizer.save(tokenizer_path)

    def _encode_split(files: list[Path]) -> np.ndarray:
        seqs: list[list[int]] = []
        for path in files:
            try:
                seq = build_structured_training_example(
                    tokenizer, path, rng=rng, context_length=context_length
                )
                if seq is not None:
                    seqs.append(seq)
            except Exception as exc:
                logger.debug("Skipping %s: %s", path.name, exc)
        if not seqs:
            return np.empty((0, context_length), dtype=np.int64)
        return np.asarray(seqs, dtype=np.int64)

    train_arr = _encode_split(train_files)
    val_arr = _encode_split(val_files)

    train_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(train_path, sequences=train_arr)
    np.savez_compressed(val_path, sequences=val_arr)

    metadata = {
        "tokenizer_version": tokenizer.version,
        "vocab_size": tokenizer.vocab_size,
        "context_length": context_length,
        "dataset": "Nottingham MIDI Dataset (Folk)",
        "train_sequences": int(len(train_arr)),
        "val_sequences": int(len(val_arr)),
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    logger.info(
        "Saved REMI dataset: train=%s, val=%s, vocab=%d",
        train_arr.shape,
        val_arr.shape,
        tokenizer.vocab_size,
    )
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build REMI tokenized dataset for Transformer.")
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()
    prepare_remi_dataset(max_files=args.max_files)
