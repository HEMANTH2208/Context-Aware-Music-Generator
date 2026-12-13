"""Dataset preparation pipeline: download, parse, encode, split, and save."""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from config import (
    BEATS_PER_STEP,
    DATASET_METADATA_PATH,
    MAX_CONSECUTIVE_RESTS,
    MAX_PITCH,
    MIN_PITCH,
    NOTE_MAPPING_PATH,
    PROCESSED_DATASET_DIR,
    RAW_DATASET_DIR,
    REST_TOKEN_ID,
    SEQUENCE_LENGTH,
    SPLIT_RANDOM_SEED,
    TEST_DATA_PATH,
    TEST_SPLIT,
    TRAIN_DATA_PATH,
    TRAIN_SPLIT,
    VAL_DATA_PATH,
    VAL_SPLIT,
    VOCAB_SIZE,
    ensure_project_directories,
)
from preprocessing.dataset_manager import ensure_dataset
from preprocessing.midi_parser import ParsedMelody, parse_midi_file
from preprocessing.sequence_encoder import (
    create_note_mapping,
    create_sliding_windows,
    encode_melody_to_tokens,
    save_note_mapping,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def split_file_records(
    records: list[tuple[Path, list[int]]],
    train_ratio: float = TRAIN_SPLIT,
    val_ratio: float = VAL_SPLIT,
    test_ratio: float = TEST_SPLIT,
    seed: int = SPLIT_RANDOM_SEED,
) -> tuple[
    list[tuple[Path, list[int]]],
    list[tuple[Path, list[int]]],
    list[tuple[Path, list[int]]],
]:
    """Split per-file token sequences into train/val/test without overlapping files."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    shuffled = list(records)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    # Ensure non-empty val/test when enough files exist
    if total >= 3:
        train_end = max(1, min(train_end, total - 2))
        val_end = max(train_end + 1, min(val_end, total - 1))

    return shuffled[:train_end], shuffled[train_end:val_end], shuffled[val_end:]


def prepare_dataset(
    raw_dir: Path = RAW_DATASET_DIR,
    custom_dir: Path | None = None,
    processed_dir: Path = PROCESSED_DATASET_DIR,
    mapping_path: Path = NOTE_MAPPING_PATH,
    sequence_length: int = SEQUENCE_LENGTH,
    inspect_only: bool = False,
) -> dict[str, Any]:
    """Run the full dataset discovery, parsing, encoding, splitting, and saving pipeline."""
    ensure_project_directories()
    processed_dir.mkdir(parents=True, exist_ok=True)

    midi_files = ensure_dataset(dataset_dir=raw_dir, custom_dir=custom_dir)
    mapping = create_note_mapping()

    parsed_melodies: list[ParsedMelody] = []
    skipped_files: list[dict[str, str]] = []
    file_token_records: list[tuple[Path, list[int]]] = []

    total_extracted_notes = 0
    total_excluded_notes = 0
    pitch_counter: Counter[int] = Counter()

    for midi_path in midi_files:
        melody, reason = parse_midi_file(midi_path)
        if melody is None:
            skipped_files.append({"file": str(midi_path), "reason": reason or "Unknown"})
            continue

        tokens, excluded = encode_melody_to_tokens(melody, mapping)
        total_extracted_notes += len(melody.notes)
        total_excluded_notes += excluded

        for note in melody.notes:
            if MIN_PITCH <= note.pitch <= MAX_PITCH:
                pitch_counter[note.pitch] += 1

        if len(tokens) <= sequence_length:
            skipped_files.append(
                {
                    "file": str(midi_path),
                    "reason": f"Encoded length ({len(tokens)}) <= sequence_length ({sequence_length})",
                }
            )
            continue

        parsed_melodies.append(melody)
        file_token_records.append((midi_path, tokens))

    if not file_token_records:
        raise RuntimeError(
            "No MIDI files produced valid training sequences longer than "
            f"{sequence_length} tokens."
        )

    train_rec, val_rec, test_rec = split_file_records(file_token_records)

    x_train, y_train = create_sliding_windows([t for _, t in train_rec], sequence_length)
    x_val, y_val = create_sliding_windows([t for _, t in val_rec], sequence_length)
    x_test, y_test = create_sliding_windows([t for _, t in test_rec], sequence_length)

    avg_notes = (
        total_extracted_notes / len(parsed_melodies) if parsed_melodies else 0.0
    )

    metadata: dict[str, Any] = {
        "total_midi_files": len(midi_files),
        "processed_files": len(file_token_records),
        "skipped_files_count": len(skipped_files),
        "skipped_files_sample": skipped_files[:20],
        "total_extracted_notes": total_extracted_notes,
        "excluded_out_of_range_notes": total_excluded_notes,
        "average_notes_per_melody": round(avg_notes, 2),
        "pitch_range": [MIN_PITCH, MAX_PITCH],
        "vocab_size": VOCAB_SIZE,
        "rest_token_id": REST_TOKEN_ID,
        "sequence_length": sequence_length,
        "rhythmic_grid": {
            "beats_per_step": BEATS_PER_STEP,
            "max_consecutive_rests": MAX_CONSECUTIVE_RESTS,
        },
        "splits": {
            "train_files": len(train_rec),
            "val_files": len(val_rec),
            "test_files": len(test_rec),
            "train_sequences": int(len(x_train)),
            "val_sequences": int(len(x_val)),
            "test_sequences": int(len(x_test)),
        },
        "pitch_distribution": {str(k): v for k, v in sorted(pitch_counter.items())},
    }

    logger.info("=== Dataset Inspection Summary ===")
    logger.info("Total MIDI files        : %d", metadata["total_midi_files"])
    logger.info("Successfully processed  : %d", metadata["processed_files"])
    logger.info("Skipped files           : %d", metadata["skipped_files_count"])
    logger.info("Total extracted notes   : %d", metadata["total_extracted_notes"])
    logger.info("Excluded out-of-range   : %d", metadata["excluded_out_of_range_notes"])
    logger.info("Avg notes per melody    : %.2f", metadata["average_notes_per_melody"])
    logger.info(
        "Sequences (train/val/test): %d / %d / %d",
        len(x_train),
        len(x_val),
        len(x_test),
    )

    if inspect_only:
        logger.info("Inspect-only mode enabled; skipping disk writes.")
        return metadata

    save_note_mapping(mapping, mapping_path)

    train_out = processed_dir / TRAIN_DATA_PATH.name
    val_out = processed_dir / VAL_DATA_PATH.name
    test_out = processed_dir / TEST_DATA_PATH.name
    meta_out = processed_dir / DATASET_METADATA_PATH.name

    np.savez_compressed(train_out, X=x_train, y=y_train)
    np.savez_compressed(val_out, X=x_val, y=y_val)
    np.savez_compressed(test_out, X=x_test, y=y_test)

    with meta_out.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    logger.info("Saved processed datasets to %s", processed_dir)
    return metadata


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, inspect, and preprocess the Nottingham MIDI dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional path to a manually supplied local MIDI dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATASET_DIR,
        help="Directory to write processed .npz arrays and metadata.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Inspect and report dataset statistics without writing processed files.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    prepare_dataset(
        custom_dir=args.dataset_dir,
        processed_dir=args.output_dir,
        inspect_only=args.inspect_only,
    )
