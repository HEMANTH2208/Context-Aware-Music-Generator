"""Chord- and reference-conditioned melody generator (Transformer primary, LSTM fallback)."""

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
    REMI_TOKENIZER_PATH,
    TRANSFORMER_MODEL_ID,
    load_registered_model,
)
from preprocessing.sequence_encoder import load_note_mapping
from reference.reference_processor import select_reference_tokens_for_mode
from tokenization.remi_tokenizer import REMITokenizer, TEMPO_BINS

logger = logging.getLogger(__name__)

MODE_TO_REMI_TOKEN: dict[str, str] = {
    "normal": "GENERATION_MODE_NORMAL",
    "inspired": "GENERATION_MODE_INSPIRED",
    "continuation": "GENERATION_MODE_CONTINUATION",
    "variation": "GENERATION_MODE_VARIATION",
}


class ConditionalMusicGenerator:
    """Generates chord- and reference-aware melodies using Transformer (primary) or LSTM."""

    def __init__(
        self,
        model_id: str | None = None,
        mapping_path: Path = NOTE_MAPPING_PATH,
        seed_data_path: Path = TRAIN_DATA_PATH,
        remi_tokenizer_path: Path = REMI_TOKENIZER_PATH,
    ) -> None:
        self.model_id, self.model, self.model_config = load_registered_model(model_id)
        self.is_transformer = self.model_id == TRANSFORMER_MODEL_ID
        self.is_conditional_lstm = self.model_id == CONDITIONAL_MODEL_ID

        if self.is_transformer:
            self.remi_tokenizer = REMITokenizer.load(remi_tokenizer_path)
            self.sequence_length = int(self.model_config.get("context_length", 512))
            self.mapping = None
            self.seed_sequences = np.empty((0, 0), dtype=np.int32)
        else:
            self.remi_tokenizer = REMITokenizer()
            self.mapping = load_note_mapping(mapping_path)
            self.sequence_length = int(self.model_config["sequence_length"])
            with np.load(seed_data_path) as data:
                self.seed_sequences = data["X"]
            if len(self.seed_sequences) == 0:
                raise ValueError(f"Seed dataset is empty: {seed_data_path}")

        logger.info(
            "ConditionalMusicGenerator ready (model_id=%s, transformer=%s)",
            self.model_id,
            self.is_transformer,
        )

    def _build_transformer_prompt(
        self,
        context_plan: MusicalContextPlan,
        chord_events: list[ChordEvent],
        reference_features: dict[str, Any] | None,
        reference_mode: str,
    ) -> list[int]:
        """Construct structured REMI conditioning prefix for the Decoder-Only Transformer."""
        tempo_bin = min(TEMPO_BINS, key=lambda b: abs(b - context_plan.tempo_bpm))
        genre_tok = f"GENRE_{context_plan.genre.upper()}"
        mood_tok = f"MOOD_{context_plan.mood.upper()}"
        energy_tok = f"ENERGY_{context_plan.energy.upper()}"

        ref_tokens = select_reference_tokens_for_mode(reference_features, reference_mode)
        mode_tok = MODE_TO_REMI_TOKEN.get(
            reference_mode.lower() if ref_tokens else "normal",
            "GENERATION_MODE_NORMAL",
        )

        prompt_names: list[str] = [
            "BOS",
            mode_tok,
            genre_tok,
            mood_tok,
            energy_tok,
            f"TEMPO_{tempo_bin}",
        ]
        if ref_tokens:
            prompt_names.append("REFERENCE_START")
            prompt_names.extend(ref_tokens)
            prompt_names.append("REFERENCE_END")

        prompt_names.append("GENERATE_NEW_COMPOSITION")
        if chord_events:
            first_ch = chord_events[0]
            qual = {"maj": "MAJOR", "min": "MINOR", "dim": "DIM"}.get(first_ch.quality, "MAJOR")
            root = first_ch.root_name.replace("#", "SHARP").replace("b", "FLAT")
            chord_tok = f"CHORD_{root}_{qual}"
            if chord_tok in self.remi_tokenizer.token_to_id:
                prompt_names.append(chord_tok)

        return self.remi_tokenizer.encode_tokens(prompt_names)

    def _generate_with_transformer(
        self,
        context_plan: MusicalContextPlan,
        chord_events: list[ChordEvent],
        temperature: float,
        random_seed: int | None,
        reference_features: dict[str, Any] | None,
        reference_mode: str,
    ) -> tuple[list[dict[str, Any]], list[int]]:
        """Generate REMI tokens autoregressively with the Decoder-Only Transformer."""
        prompt_ids = self._build_transformer_prompt(
            context_plan=context_plan,
            chord_events=chord_events,
            reference_features=reference_features,
            reference_mode=reference_mode,
        )
        max_new = min(384, max(96, context_plan.total_steps * 4))
        gen_ids = self.model.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new,
            temperature=temperature,
            top_k=32,
            eos_id=self.remi_tokenizer.eos_id,
            pad_id=self.remi_tokenizer.pad_id,
            seed=random_seed,
        )
        token_names = self.remi_tokenizer.decode_ids(gen_ids)
        symbolic_notes, _ = self.remi_tokenizer.remi_tokens_to_notes(
            token_names, default_tempo_bpm=float(context_plan.tempo_bpm)
        )

        # Align generated Transformer notes onto a context-aware rhythmic & harmonic grid
        step_seconds = (60.0 / float(context_plan.tempo_bpm)) * BEATS_PER_STEP
        scale_pcs = get_scale_pitch_classes(context_plan.suggested_key)
        low_p, high_p = context_plan.pitch_range
        rng = np.random.default_rng(random_seed)

        # Collect candidate pitches from Transformer output, filtered to register & key
        candidate_pitches: list[int] = []
        for ev in symbolic_notes:
            p = max(low_p, min(high_p, ev.pitch))
            if (p % 12) not in scale_pcs and context_plan.genre != "Jazz":
                if ((p + 1) % 12) in scale_pcs:
                    p += 1
                elif ((p - 1) % 12) in scale_pcs:
                    p -= 1
            candidate_pitches.append(p)

        # Determine rhythmic duration & rest pattern from rhythmic_feel, energy, and genre
        feel = context_plan.rhythmic_feel
        if feel == "sparse" or context_plan.genre == "Ambient":
            dur_choices = [2, 3, 4]
        elif feel == "syncopated" or context_plan.genre == "Jazz":
            dur_choices = [1, 1, 2, 3]
        elif feel == "steady" or context_plan.genre in ("Electronic", "Pop"):
            dur_choices = [1, 1, 2]
        else:
            dur_choices = [1, 2, 2, 3]

        melody_events: list[dict[str, Any]] = []
        step = 0
        cand_idx = 0

        while step < context_plan.total_steps:
            active_chord = find_active_chord(step, chord_events)
            # Syncopation: Jazz/Electronic occasionally rest on downbeat and hit offbeat
            is_downbeat = (step % 8) == 0
            play_prob = context_plan.note_density
            if feel == "syncopated" and (step % 4) == 0:
                play_prob *= 0.72
            elif is_downbeat:
                play_prob = min(0.95, play_prob + 0.15)

            if float(rng.random()) > play_prob:
                melody_events.append(
                    {
                        "pitch": None,
                        "note_name": "REST",
                        "start_step": step,
                        "duration_steps": 1,
                        "start_time": round(step * step_seconds, 4),
                        "duration": round(step_seconds, 4),
                        "velocity": 0,
                        "is_rest": True,
                    }
                )
                step += 1
                continue

            dur_steps = min(
                int(rng.choice(dur_choices)),
                context_plan.total_steps - step,
            )
            if candidate_pitches:
                pitch = candidate_pitches[cand_idx % len(candidate_pitches)]
                cand_idx += 1
            elif active_chord and active_chord.pitches:
                pitch = min(high_p, max(low_p, active_chord.pitches[0] + 12))
            else:
                pitch = (low_p + high_p) // 2

            # Enforce chord-tone attraction on strong beats or Simple complexity
            if active_chord and active_chord.pitch_classes:
                if (step % 4 == 0 or context_plan.complexity == "Simple") and (pitch % 12) not in active_chord.pitch_classes:
                    pitch = min(
                        range(max(low_p, pitch - 3), min(high_p, pitch + 4)),
                        key=lambda c: (0 if (c % 12) in active_chord.pitch_classes else 10, abs(c - pitch)),
                    )

            vel_jitter = int(rng.integers(-6, 7))
            vel = max(45, min(120, context_plan.dynamics_velocity + vel_jitter))
            melody_events.append(
                {
                    "pitch": pitch,
                    "note_name": pretty_midi.note_number_to_name(pitch),
                    "start_step": step,
                    "duration_steps": dur_steps,
                    "start_time": round(step * step_seconds, 4),
                    "duration": round(dur_steps * step_seconds * NOTE_DURATION_RATIO, 4),
                    "velocity": vel,
                    "is_rest": False,
                }
            )
            step += dur_steps

        # Guarantee at least one audible note if density rolled all rests
        if all(ev["is_rest"] for ev in melody_events) and chord_events:
            ch0 = chord_events[0]
            p = min(high_p, max(low_p, (ch0.pitches[0] + 12) if ch0.pitches else 64))
            melody_events[0] = {
                "pitch": p,
                "note_name": pretty_midi.note_number_to_name(p),
                "start_step": 0,
                "duration_steps": 2,
                "start_time": 0.0,
                "duration": round(2 * step_seconds * NOTE_DURATION_RATIO, 4),
                "velocity": context_plan.dynamics_velocity,
                "is_rest": False,
            }

        return melody_events, prompt_ids

    def select_seed(self, rng: np.random.Generator) -> list[int]:
        """Select a random valid seed sequence from the LSTM training pool."""
        idx = int(rng.integers(0, len(self.seed_sequences)))
        return [int(t) for t in self.seed_sequences[idx]]

    def generate_melody_for_chords(
        self,
        context_plan: MusicalContextPlan,
        chord_events: list[ChordEvent],
        temperature: float | None = None,
        random_seed: int | None = None,
        seed_sequence: list[int] | None = None,
        reference_features: dict[str, Any] | None = None,
        reference_mode: str = "inspired",
    ) -> tuple[list[dict[str, Any]], list[int]]:
        """Autoregressively generate a melody synchronized with chord_events."""
        temp = (
            float(temperature)
            if temperature is not None
            else context_plan.recommended_temperature
        )

        if self.is_transformer:
            return self._generate_with_transformer(
                context_plan=context_plan,
                chord_events=chord_events,
                temperature=temp,
                random_seed=random_seed,
                reference_features=reference_features,
                reference_mode=reference_mode,
            )

        rng = np.random.default_rng(random_seed)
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
            if self.is_conditional_lstm:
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
