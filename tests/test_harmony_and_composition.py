"""Tests for rule-based harmony, bass, multi-track MIDI composition, and editing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pretty_midi

from composition.composition_manager import CompositionManager
from composition.instrument_manager import resolve_instrument_assignments
from composition.midi_composer import compose_multitrack_midi
from config import VOCAB_SIZE
from context.context_mapper import map_context_to_music
from generation.bass_generator import generate_bass_line
from generation.conditional_generator import ConditionalMusicGenerator
from harmony.chord_generator import generate_chord_progression, get_scale_pitch_classes
from harmony.harmony_validator import apply_harmonic_bias
from model.architecture import build_lstm_model
from preprocessing.sequence_encoder import create_note_mapping, save_note_mapping


def _make_mock_conditional_generator(tmp_path: Path, monkeypatch) -> ConditionalMusicGenerator:
    seq_len = 8
    model = build_lstm_model(vocab_size=VOCAB_SIZE, sequence_length=seq_len)
    model_path = tmp_path / "music_model.keras"
    model.save(model_path)

    mapping = create_note_mapping()
    mapping_path = tmp_path / "note_mapping.json"
    save_note_mapping(mapping, mapping_path)

    cfg_path = tmp_path / "model_config.json"
    cfg_path.write_text(json.dumps({"vocab_size": VOCAB_SIZE, "sequence_length": seq_len}), encoding="utf-8")

    seed_path = tmp_path / "train.npz"
    np.savez_compressed(
        seed_path,
        X=np.full((4, seq_len), 12, dtype=np.int32),
        y=np.full((4,), 14, dtype=np.int32),
    )

    monkeypatch.setattr("model.model_registry.MODEL_PATH", model_path)
    monkeypatch.setattr("model.model_registry.MODEL_CONFIG_PATH", cfg_path)
    monkeypatch.setattr("model.model_registry.CONDITIONAL_MODEL_PATH", tmp_path / "missing_cond.keras")
    monkeypatch.setattr("model.model_registry.CONDITIONAL_MODEL_CONFIG_PATH", tmp_path / "missing_cond.json")

    return ConditionalMusicGenerator(
        model_id="baseline_lstm",
        mapping_path=mapping_path,
        seed_data_path=seed_path,
    )


def test_chord_progression_and_harmonic_bias() -> None:
    plan = map_context_to_music(genre="Classical", mood="Happy", tempo=120, duration_seconds=16)
    chords = generate_chord_progression(plan, seed=42)
    assert len(chords) >= 2
    assert chords[0].start_time == 0.0
    assert all(ch.measure >= 1 for ch in chords)

    scale_pcs = get_scale_pitch_classes(plan.suggested_key)
    mapping = create_note_mapping()
    uniform = np.full((VOCAB_SIZE,), 1.0 / VOCAB_SIZE)
    biased = apply_harmonic_bias(
        uniform, chords[0], scale_pcs, mapping, plan.pitch_range, plan.note_density
    )
    assert np.isclose(np.sum(biased), 1.0)
    assert np.all(biased >= 0.0)


def test_multitrack_midi_composition_and_reopen(tmp_path: Path) -> None:
    plan = map_context_to_music(
        genre="Pop",
        mood="Happy",
        instruments=["Piano", "Strings", "Bass", "Percussion"],
        tempo=120,
        duration_seconds=12,
    )
    chords = generate_chord_progression(plan, seed=7)
    bass = generate_bass_line(chords, tempo_bpm=plan.tempo_bpm, energy=plan.energy)
    melody = [
        {"pitch": 60, "note_name": "C4", "start_step": 0, "duration_steps": 1, "start_time": 0.0, "duration": 0.2, "velocity": 90, "is_rest": False},
        {"pitch": 64, "note_name": "E4", "start_step": 1, "duration_steps": 1, "start_time": 0.25, "duration": 0.2, "velocity": 90, "is_rest": False},
    ]
    assignments = resolve_instrument_assignments(plan.instruments)
    out_path = compose_multitrack_midi(
        melody_events=melody,
        chord_events=[c.to_dict() for c in chords],
        bass_events=bass,
        tempo_bpm=plan.tempo_bpm,
        instrument_assignments=assignments,
        total_steps=plan.total_steps,
        energy=plan.energy,
        output_dir=tmp_path,
    )
    assert out_path.exists()
    reopened = pretty_midi.PrettyMIDI(str(out_path))
    assert len(reopened.instruments) == 4  # Melody, Chords, Bass, Percussion


def test_editable_composition_preserves_tracks(tmp_path: Path, monkeypatch) -> None:
    cond_gen = _make_mock_conditional_generator(tmp_path, monkeypatch)
    manager = CompositionManager(generator=cond_gen, outputs_dir=tmp_path)

    state = manager.create_composition(
        genre="Folk", mood="Calm", tempo=100, duration_seconds=12, random_seed=10
    )
    orig_chords = [c.symbol for c in state.chord_events]
    orig_bass = list(state.bass_events)

    # Regenerate melody only: chords and bass must remain identical
    updated = manager.regenerate_melody(state.composition_id, random_seed=99)
    assert [c.symbol for c in updated.chord_events] == orig_chords
    assert updated.bass_events == orig_bass
    assert Path(updated.midi_path).exists()

    # Without Bass selected, bass_events must be empty and bass disabled
    no_bass_state = manager.create_composition(
        genre="Cinematic",
        mood="Romantic",
        instruments=["Piano", "Strings", "Synthesizer"],
        tempo=120,
        duration_seconds=12,
        random_seed=21,
    )
    assert no_bass_state.instrument_assignments["bass"]["enabled"] is False
    assert no_bass_state.bass_events == []
    assert "Bass" not in no_bass_state.instrument_assignments["selected"]

    # Regenerate chords: updates chords & preserves melody length
    orig_mel_len = len(updated.melody_events)
    updated_chords = manager.regenerate_chords(state.composition_id, random_seed=55)
    assert len(updated_chords.melody_events) == orig_mel_len

    # Update tempo and instruments
    updated_meta = manager.update_composition(
        state.composition_id, tempo=130, instruments=["Guitar", "Piano", "Bass"]
    )
    assert updated_meta.context_plan.tempo_bpm == 130
    assert updated_meta.instrument_assignments["melody"]["name"] == "Guitar"
