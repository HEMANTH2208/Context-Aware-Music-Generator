"""Unit tests for context-to-music mapping and condition encoding."""

from __future__ import annotations

import pytest

from context.condition_encoder import (
    CHORD_NONE_ID,
    CHORD_VOCAB_SIZE,
    build_condition_inputs,
    encode_chord_symbol,
    encode_energy,
    encode_genre,
    encode_mood,
    normalize_tempo,
)
from context.context_mapper import get_available_options, map_context_to_music


def test_context_mapping_defaults_and_options() -> None:
    plan = map_context_to_music()
    assert plan.genre == "Folk"
    assert plan.mood == "Calm"
    assert 60 <= plan.tempo_bpm <= 160
    assert plan.total_steps >= 16
    assert len(plan.instruments) >= 1
    assert len(plan.limitations) >= 1

    opts = get_available_options()
    assert "Folk" in opts["genres"]
    assert opts["dataset_learned_genres"] == ["Folk"]


def test_context_mapping_cinematic_emotional_low_energy() -> None:
    plan = map_context_to_music(
        genre="Cinematic",
        mood="Emotional",
        situation="Emotional film scene",
        energy="Low",
        tempo=75,
        duration_seconds=30,
        complexity="Moderate",
    )
    assert plan.tempo_bpm == 75
    assert plan.tonality == "minor"
    assert plan.chord_characteristics == "suspended"
    assert plan.note_density < 0.65
    assert any("Nottingham Folk" in msg for msg in plan.limitations)


def test_context_validation_errors() -> None:
    with pytest.raises(ValueError):
        map_context_to_music(genre="Polka")
    with pytest.raises(ValueError):
        map_context_to_music(mood="Furious")
    with pytest.raises(ValueError):
        map_context_to_music(tempo=300)
    with pytest.raises(ValueError):
        map_context_to_music(duration_seconds=5)


def test_condition_encoder_shapes_and_bounds() -> None:
    assert encode_genre("Folk") == 0
    assert encode_mood("Happy") == 0
    assert encode_energy("Low") == 0.0
    assert encode_energy("High") == 1.0
    assert normalize_tempo(60) == 0.0
    assert normalize_tempo(160) == 1.0

    c_maj = encode_chord_symbol("C", "maj")
    a_min = encode_chord_symbol("A", "min")
    assert 0 <= c_maj < CHORD_VOCAB_SIZE
    assert 0 <= a_min < CHORD_VOCAB_SIZE
    assert c_maj != a_min
    assert encode_chord_symbol("Invalid", "maj") == CHORD_NONE_ID

    batch = build_condition_inputs("Folk", "Calm", "Medium", 110, chord_id=c_maj, batch_size=4)
    assert batch["genre_input"].shape == (4, 1)
    assert batch["mood_input"].shape == (4, 1)
    assert batch["chord_input"].shape == (4, 1)
    assert batch["numeric_input"].shape == (4, 2)
