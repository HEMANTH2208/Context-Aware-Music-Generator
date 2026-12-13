"""Chord-conditioned melody generator supporting baseline and conditional LSTMs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pretty_midi

from config import (
    BEATS_PER_STEP,
    NOTE_DURATION_RATIO,
    NOTE_MAPPING_PATH,
    TRAIN_DATA_PATH,
)
from context.condition_encoder import CHORD_NONE_ID, build_condition_inputs
from context.context_mapper import MusicalContextPlan
from generation.sampler import sample_next_token
from harmony.chord_generator import ChordEvent, get_scale_pitch_classes
from harmony.harmony_validator import apply_harmonic_bias, find_active_chord
from model.model_registry import (
    CONDITIONAL_MODEL_ID,
    load_registered_model,
)
from preprocessing.sequence_encoder import load_note_mapping

logger = logging.getLogger(__name__)


class ConditionalMusicGenerator:
    """Generates chord-aware monophonic melodies using the active registered LSTM."""

    def __init__(
        self,
        model_id: str | None = None,
        mapping_path: Path = NOTE_MAPPING_PATH,
        seed_data_path: Path = TRAIN_DATA_PATH,
    ) -> None:
        self.model_id, self.model, self.model_config = load_registered_model(model_id)
        self.mapping = load_note_mapping(mapping_path)
        self.sequence_length = int(self.model_config["sequence_length"])
        self.is_conditional = self.model_id == CONDITIONAL_MODEL_ID

        with np.load(seed_data_path) as data:
            self.seed_sequences: np.ndarray = data["X"]
        if len(self.seed_sequences) == 0:
            raise ValueError(f"Seed dataset is empty: {seed_data_path}")

        logger.info(
            "ConditionalMusicGenerator ready (model_id=%s, seq_len=%d)",
            self.model_id,
            self.sequence_length,
        )

    def select_seed(self, rng: np.random.Generator) -> list[int]:
        """Select a random valid seed sequence from the training pool."""
        idx = int(rng.integers(0, len(self.seed_sequences)))
        return [int(t) for t in self.seed_sequences[idx]]

    def generate_melody_for_chords(
        self,
        context_plan: MusicalContextPlan,
        chord_events: list[ChordEvent],
        temperature: float | None = None,
        random_seed: int | None = None,
        seed_sequence: list[int] | None = None,
    ) -> tuple[list[dict[str, Any]], list[int]]:
        """Autoregressively generate a melody synchronized with chord_events."""
        rng = np.random.default_rng(random_seed)
        temp = (
            float(temperature)
            if temperature is not None
            else context_plan.recommended_temperature
        )

        used_seed = (
            list(seed_sequence)
            if seed_sequence is not None and len(seed_sequence) == self.sequence_length
            else self.select_seed(rng)
        )
        window = list(used_seed)

        scale_pcs = get_scale_pitch_classes(context_plan.suggested_key)
        id_to_token: dict[str, str | int] = self.mapping["id_to_token"]
        rest_id = int(self.mapping["rest_token_id"])
        step_seconds = (60.0 / float(context_plan.tempo_bpm)) * BEATS_PER_STEP
        note_duration = step_seconds * NOTE_DURATION_RATIO

        melody_events: list[dict[str, Any]] = []

        for step in range(context_plan.total_steps):
            active_chord = find_active_chord(step, chord_events)
            chord_id = active_chord.chord_id if active_chord is not None else CHORD_NONE_ID

            seq_arr = np.asarray([window], dtype=np.int32)
            if self.is_conditional:
                inputs = build_condition_inputs(
                    genre=context_plan.genre,
                    mood=context_plan.mood,
                    energy=context_plan.energy,
                    tempo_bpm=context_plan.tempo_bpm,
                    chord_id=chord_id,
                    batch_size=1,
                )
                inputs["note_sequence"] = seq_arr
                raw_probs = self.model(inputs, training=False).numpy()[0]
            else:
                raw_probs = self.model(seq_arr, training=False).numpy()[0]

            biased_probs = apply_harmonic_bias(
                probabilities=raw_probs,
                chord_event=active_chord,
                scale_pitch_classes=scale_pcs,
                mapping=self.mapping,
                pitch_range=context_plan.pitch_range,
                note_density=context_plan.note_density,
            )
            next_token = sample_next_token(biased_probs, temperature=temp, rng=rng)
            window = window[1:] + [next_token]

            start_time = round(step * step_seconds, 4)
            if next_token == rest_id:
                melody_events.append(
                    {
                        "pitch": None,
                        "note_name": "REST",
                        "start_step": step,
                        "duration_steps": 1,
                        "start_time": start_time,
                        "duration": round(step_seconds, 4),
                        "velocity": 0,
                        "is_rest": True,
                    }
                )
            else:
                pitch = int(id_to_token[str(next_token)])
                melody_events.append(
                    {
                        "pitch": pitch,
                        "note_name": pretty_midi.note_number_to_name(pitch),
                        "start_step": step,
                        "duration_steps": 1,
                        "start_time": start_time,
                        "duration": round(note_duration, 4),
                        "velocity": context_plan.dynamics_velocity,
                        "is_rest": False,
                    }
                )

        return melody_events, used_seed
