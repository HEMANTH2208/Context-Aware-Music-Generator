"""Tests for optional MIDI and audio reference analysis."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
from werkzeug.datastructures import FileStorage

from context.context_mapper import map_context_to_music
from reference.reference_processor import analyze_uploaded_reference, apply_reference_to_plan


def test_midi_reference_analysis_and_context_blend(tmp_path: Path) -> None:
    midi = pretty_midi.PrettyMIDI(initial_tempo=132.0)
    inst = pretty_midi.Instrument(program=0, name="Piano")
    for i, pitch in enumerate([60, 64, 67, 72, 67, 64, 60, 67]):
        inst.notes.append(
            pretty_midi.Note(velocity=90, pitch=pitch, start=i * 0.25, end=i * 0.25 + 0.2)
        )
    midi.instruments.append(inst)
    midi_path = tmp_path / "ref.mid"
    midi.write(str(midi_path))

    with midi_path.open("rb") as fh:
        fs = FileStorage(stream=fh, filename="ref.mid", content_type="audio/midi")
        features = analyze_uploaded_reference(fs)

    assert features["source_type"] == "midi"
    assert features["tempo_bpm"] == 132
    assert features["note_count"] == 8
    assert len(features["extracted_pitches"]) == 8
    assert len(features["remi_tokens"]) > 0

    base_plan = map_context_to_music(genre="Folk", mood="Calm", tempo=90)
    blended = apply_reference_to_plan(
        base_plan,
        features,
        {"similar_tempo": True, "similar_harmony": True, "similar_rhythm": True, "similar_energy": True},
    )
    assert blended.tempo_bpm == 132


def test_wav_reference_analysis(tmp_path: Path) -> None:
    sr = 22050
    t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
    audio = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    wav_path = tmp_path / "tone.wav"
    sf.write(str(wav_path), audio, sr)

    with wav_path.open("rb") as fh:
        fs = FileStorage(stream=fh, filename="tone.wav", content_type="audio/wav")
        features = analyze_uploaded_reference(fs)

    assert features["source_type"] == "audio"
    assert 60 <= features["tempo_bpm"] <= 160
    assert "disclaimer" in features
    assert "extracted_pitches" in features
    assert "remi_tokens" in features


def test_invalid_reference_rejected() -> None:
    bad_fs = FileStorage(stream=io.BytesIO(b"hello"), filename="notes.txt")
    with pytest.raises(ValueError):
        analyze_uploaded_reference(bad_fs)

    empty_fs = FileStorage(stream=io.BytesIO(b""), filename="empty.mid")
    with pytest.raises(ValueError):
        analyze_uploaded_reference(empty_fs)
