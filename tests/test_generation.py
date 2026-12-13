"""Unit tests for temperature sampling, autoregressive generation, and MIDI export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pretty_midi
import pytest

from config import REST_TOKEN_ID, VOCAB_SIZE
from generation.midi_exporter import export_tokens_to_midi, tokens_to_note_events
from generation.music_generator import MusicGenerator, validate_generation_params
from generation.sampler import sample_next_token, validate_temperature
from model.architecture import build_lstm_model
from preprocessing.sequence_encoder import create_note_mapping, save_note_mapping


def test_temperature_validation_and_invalid_probabilities() -> None:
    assert validate_temperature(0.8) == 0.8
    with pytest.raises(ValueError):
        validate_temperature(0.2)
    with pytest.raises(ValueError):
        validate_temperature(2.0)
    with pytest.raises(ValueError):
        validate_temperature(float("nan"))

    with pytest.raises(ValueError):
        sample_next_token(np.array([0.5, float("nan"), 0.5]), temperature=0.8)
    with pytest.raises(ValueError):
        sample_next_token(np.array([0.0, 0.0, 0.0]), temperature=0.8)
    with pytest.raises(ValueError):
        sample_next_token(np.array([-0.1, 0.6, 0.5]), temperature=0.8)


def test_midi_export_and_tempo_timing(tmp_path: Path) -> None:
    mapping = create_note_mapping()
    # Token 12 = pitch 60 (C4), REST_TOKEN_ID = REST, Token 16 = pitch 64 (E4)
    tokens = [12, REST_TOKEN_ID, 16]

    path_60, events_60 = export_tokens_to_midi(
        tokens, mapping, tempo_bpm=60, output_dir=tmp_path, filename="t60.mid"
    )
    path_120, events_120 = export_tokens_to_midi(
        tokens, mapping, tempo_bpm=120, output_dir=tmp_path, filename="t120.mid"
    )

    assert len(events_60) == 3
    assert events_60[1]["is_rest"] is True
    assert events_60[1]["pitch"] is None

    # At 60 BPM, half-beat = 0.5s; at 120 BPM, half-beat = 0.25s
    assert events_60[2]["start_time"] == pytest.approx(1.0, abs=1e-4)
    assert events_120[2]["start_time"] == pytest.approx(0.5, abs=1e-4)

    reopened = pretty_midi.PrettyMIDI(str(path_60))
    notes = reopened.instruments[0].notes
    assert len(notes) == 2  # REST does not create an audible note
    assert [n.pitch for n in notes] == [60, 64]


def test_generation_reproducibility_and_length(tmp_path: Path) -> None:
    seq_len = 8
    model = build_lstm_model(vocab_size=VOCAB_SIZE, sequence_length=seq_len)
    model_path = tmp_path / "music_model.keras"
    model.save(model_path)

    mapping = create_note_mapping()
    mapping_path = tmp_path / "note_mapping.json"
    save_note_mapping(mapping, mapping_path)

    config_path = tmp_path / "model_config.json"
    config_path.write_text(
        json.dumps(
            {
                "vocab_size": VOCAB_SIZE,
                "sequence_length": seq_len,
                "rhythmic_grid": {"beats_per_step": 0.5, "note_duration_ratio": 0.85},
            }
        ),
        encoding="utf-8",
    )

    seed_path = tmp_path / "train.npz"
    x_seed = np.full((5, seq_len), 12, dtype=np.int32)
    y_seed = np.full((5,), 14, dtype=np.int32)
    np.savez_compressed(seed_path, X=x_seed, y=y_seed)

    gen = MusicGenerator(
        model_path=model_path,
        config_path=config_path,
        mapping_path=mapping_path,
        seed_data_path=seed_path,
    )

    res1 = gen.generate_melody(
        num_notes=55, temperature=0.8, tempo=110, random_seed=42, output_dir=tmp_path
    )
    res2 = gen.generate_melody(
        num_notes=55, temperature=0.8, tempo=110, random_seed=42, output_dir=tmp_path
    )
    assert len(res1["note_events"]) == 55
    assert res1["note_events"] == res2["note_events"]
    assert Path(res1["midi_path"]).exists()

    with pytest.raises(ValueError):
        validate_generation_params(num_notes=10)
    with pytest.raises(ValueError):
        validate_generation_params(tempo=300)
