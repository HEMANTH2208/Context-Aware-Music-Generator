"""Unit tests for dataset management, MIDI parsing, encoding, and splitting."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pretty_midi
import pytest

from config import MAX_PITCH, MIN_PITCH, REST_TOKEN_ID, VOCAB_SIZE
from preprocessing.dataset_manager import (
    ensure_dataset,
    extract_dataset,
    get_midi_files,
    is_dataset_available,
    validate_dataset,
)
from preprocessing.midi_parser import parse_midi_file
from preprocessing.prepare_dataset import prepare_dataset, split_file_records
from preprocessing.sequence_encoder import (
    create_note_mapping,
    create_sliding_windows,
    decode_tokens,
    encode_melody_to_tokens,
    load_note_mapping,
    save_note_mapping,
)


def _write_synthetic_midi(
    path: Path,
    pitches: list[int],
    step_duration: float = 0.25,
    gap_after_index: int | None = None,
    gap_duration: float = 0.75,
    tempo: float = 120.0,
) -> Path:
    """Create a valid monophonic MIDI file for testing."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    inst = pretty_midi.Instrument(program=0, name="Melody")
    current_time = 0.0
    for idx, pitch in enumerate(pitches):
        note = pretty_midi.Note(
            velocity=90,
            pitch=pitch,
            start=current_time,
            end=current_time + step_duration * 0.9,
        )
        inst.notes.append(note)
        current_time += step_duration
        if gap_after_index is not None and idx == gap_after_index:
            current_time += gap_duration
    midi.instruments.append(inst)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))
    return path


def test_parse_valid_and_invalid_midi(tmp_path: Path) -> None:
    valid_path = _write_synthetic_midi(tmp_path / "valid.mid", [60, 62, 64, 65, 67])
    melody, reason = parse_midi_file(valid_path)
    assert melody is not None
    assert reason is None
    assert [n.pitch for n in melody.notes] == [60, 62, 64, 65, 67]

    invalid_path = tmp_path / "corrupt.mid"
    invalid_path.write_bytes(b"not a midi file")
    melody_bad, reason_bad = parse_midi_file(invalid_path)
    assert melody_bad is None
    assert reason_bad is not None

    empty_midi = pretty_midi.PrettyMIDI()
    empty_path = tmp_path / "empty.mid"
    empty_midi.write(str(empty_path))
    melody_empty, reason_empty = parse_midi_file(empty_path)
    assert melody_empty is None
    assert reason_empty is not None


def test_pitch_filtering_and_rest_encoding(tmp_path: Path) -> None:
    # Include out-of-range pitches (30 < 48, 100 > 84) and a gap for REST
    pitches = [30, 60, 64, 100, 67]
    midi_path = _write_synthetic_midi(
        tmp_path / "filter_test.mid",
        pitches,
        step_duration=0.25,
        gap_after_index=1,
        gap_duration=0.5,  # at 120 BPM, half-beat = 0.25s -> ~2 REST steps
        tempo=120.0,
    )
    melody, _ = parse_midi_file(midi_path)
    assert melody is not None

    mapping = create_note_mapping()
    assert mapping["vocab_size"] == VOCAB_SIZE
    assert mapping["rest_token_id"] == REST_TOKEN_ID

    tokens, excluded = encode_melody_to_tokens(melody, mapping)
    assert excluded == 2
    assert REST_TOKEN_ID in tokens
    decoded = decode_tokens(tokens, mapping)
    assert [d for d in decoded if d != "REST"] == [60, 64, 67]
    assert all(
        MIN_PITCH <= d <= MAX_PITCH for d in decoded if isinstance(d, int)
    )


def test_mapping_persistence_consistency(tmp_path: Path) -> None:
    mapping = create_note_mapping()
    save_path = tmp_path / "note_mapping.json"
    save_note_mapping(mapping, save_path)
    loaded = load_note_mapping(save_path)
    assert loaded == mapping


def test_sliding_windows_do_not_cross_file_boundaries() -> None:
    seq_a = [0, 1, 2, 3, 4]
    seq_b = [10, 11, 12, 13, 14]
    x, y = create_sliding_windows([seq_a, seq_b], sequence_length=3)
    # seq_a yields 2 windows: [0,1,2]->3, [1,2,3]->4
    # seq_b yields 2 windows: [10,11,12]->13, [11,12,13]->14
    assert x.shape == (4, 3)
    assert y.tolist() == [3, 4, 13, 14]
    assert not any(4 in row and 10 in row for row in x.tolist())


def test_dataset_splits_do_not_overlap_files() -> None:
    records = [(Path(f"song_{i}.mid"), list(range(60))) for i in range(10)]
    train_r, val_r, test_r = split_file_records(records)
    train_files = {p for p, _ in train_r}
    val_files = {p for p, _ in val_r}
    test_files = {p for p, _ in test_r}

    assert train_files.isdisjoint(val_files)
    assert train_files.isdisjoint(test_files)
    assert val_files.isdisjoint(test_files)
    assert len(train_files) + len(val_files) + len(test_files) == 10


def test_dataset_manager_reuse_and_extract(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw" / "nottingham"
    assert not is_dataset_available(raw_dir)

    # Create a fake zip archive with nested top-level folder
    zip_path = tmp_path / "archive.zip"
    midi_src = _write_synthetic_midi(tmp_path / "src" / "a.mid", [60, 62, 64, 65])
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(midi_src, arcname="nottingham-dataset-master/MIDI/a.mid")

    extract_dataset(zip_path, target_dir=raw_dir)
    assert is_dataset_available(raw_dir)
    files = get_midi_files(raw_dir)
    assert len(files) == 1

    valid, failed = validate_dataset(raw_dir)
    assert len(valid) == 1
    assert len(failed) == 0

    # ensure_dataset should reuse without downloading
    reused = ensure_dataset(dataset_dir=raw_dir, url="http://invalid.localhost/unused.zip")
    assert reused == files


def test_prepare_dataset_end_to_end_with_custom_dir(tmp_path: Path) -> None:
    custom_dir = tmp_path / "custom_midi"
    for i in range(5):
        _write_synthetic_midi(
            custom_dir / f"melody_{i}.mid",
            [60 + (j % 12) for j in range(60)],
        )

    processed_dir = tmp_path / "processed"
    mapping_path = tmp_path / "artifacts" / "note_mapping.json"

    meta = prepare_dataset(
        custom_dir=custom_dir,
        processed_dir=processed_dir,
        mapping_path=mapping_path,
        sequence_length=10,
    )
    assert meta["processed_files"] == 5
    assert (processed_dir / "train_sequences.npz").exists()
    assert (processed_dir / "val_sequences.npz").exists()
    assert (processed_dir / "test_sequences.npz").exists()
    assert mapping_path.exists()

    train_npz = np.load(processed_dir / "train_sequences.npz")
    assert train_npz["X"].ndim == 2
    assert train_npz["X"].shape[1] == 10
