"""Unit tests for REMI tokenization, polyphony preservation, and dataset builder."""

from __future__ import annotations

from pathlib import Path

import pretty_midi

from tokenization.dataset_builder import prepare_remi_dataset
from tokenization.remi_tokenizer import REMITokenizer, SymbolicNoteEvent


def test_remi_vocabulary_and_persistence(tmp_path: Path) -> None:
    tok = REMITokenizer()
    for required in (
        "PAD", "BOS", "EOS", "BAR_START", "POSITION_0", "PITCH_60",
        "DURATION_2", "VELOCITY_4", "TEMPO_100", "CHORD_C_MAJOR",
        "INSTRUMENT_PIANO", "TRACK_MELODY", "REFERENCE_START",
        "REFERENCE_END", "GENERATION_MODE_NORMAL", "GENERATE_NEW_COMPOSITION",
    ):
        assert required in tok.token_to_id

    save_path = tmp_path / "remi_tokenizer.json"
    tok.save(save_path)
    loaded = REMITokenizer.load(save_path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.token_to_id == tok.token_to_id


def test_remi_polyphonic_roundtrip(tmp_path: Path) -> None:
    midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst = pretty_midi.Instrument(program=0, name="Piano")
    # Simultaneous chord at t=0.0 (C4, E4, G4) + melody note at t=0.5
    for pitch in (60, 64, 67):
        inst.notes.append(pretty_midi.Note(velocity=90, pitch=pitch, start=0.0, end=0.5))
    inst.notes.append(pretty_midi.Note(velocity=96, pitch=72, start=0.5, end=0.75))
    midi.instruments.append(inst)

    midi_path = tmp_path / "poly.mid"
    midi.write(str(midi_path))

    tok = REMITokenizer()
    events, tempo = tok.extract_note_events_from_midi(midi_path)
    assert len(events) == 4
    assert tempo == 120.0

    token_names = tok.notes_to_remi_tokens(events, tempo_bpm=tempo)
    assert "BAR_START" in token_names
    assert "POSITION_0" in token_names
    assert "PITCH_60" in token_names
    assert "PITCH_64" in token_names
    assert "PITCH_67" in token_names

    decoded_events, decoded_tempo = tok.remi_tokens_to_notes(token_names)
    assert len(decoded_events) == 4
    assert decoded_tempo == 120.0
    assert {e.pitch for e in decoded_events} == {60, 64, 67, 72}


def test_remi_dataset_builder_splits(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    for idx in range(6):
        midi = pretty_midi.PrettyMIDI(initial_tempo=110.0)
        inst = pretty_midi.Instrument(program=0)
        for step in range(36):
            inst.notes.append(
                pretty_midi.Note(
                    velocity=85,
                    pitch=60 + (step % 12),
                    start=step * 0.25,
                    end=step * 0.25 + 0.2,
                )
            )
        midi.instruments.append(inst)
        midi.write(str(raw_dir / f"song_{idx}.mid"))

    meta = prepare_remi_dataset(
        raw_dir=raw_dir,
        tokenizer_path=tmp_path / "tok.json",
        train_path=tmp_path / "train.npz",
        val_path=tmp_path / "val.npz",
        meta_path=tmp_path / "meta.json",
        context_length=128,
    )
    assert meta["train_sequences"] >= 1
    assert meta["val_sequences"] >= 1
