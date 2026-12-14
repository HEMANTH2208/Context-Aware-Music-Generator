"""Stateful composition manager supporting creation, evaluation, and track editing."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from composition.audio_exporter import render_midi_to_mp3
from composition.instrument_manager import resolve_instrument_assignments
from composition.midi_composer import compose_multitrack_midi
from config import BEATS_PER_STEP, OUTPUTS_DIR
from context.context_mapper import MusicalContextPlan, map_context_to_music
from evaluation.novelty_evaluator import evaluate_novelty
from evaluation.quality_evaluator import evaluate_musical_quality
from generation.bass_generator import generate_bass_line
from generation.conditional_generator import ConditionalMusicGenerator
from harmony.chord_generator import (
    ChordEvent,
    generate_chord_progression,
    get_scale_pitch_classes,
)
from harmony.harmony_validator import snap_melody_to_chords
from reference.reference_processor import apply_reference_to_plan

logger = logging.getLogger(__name__)


@dataclass
class CompositionState:
    """In-memory representation of an editable multi-track composition."""

    composition_id: str
    title: str
    context_plan: MusicalContextPlan
    model_id: str
    seed_sequence: list[int]
    chord_events: list[ChordEvent]
    melody_events: list[dict[str, Any]]
    bass_events: list[dict[str, Any]]
    instrument_assignments: dict[str, Any]
    temperature: float
    midi_filename: str
    midi_path: Path
    mp3_filename: str = ""
    mp3_path: Path | None = None
    reference_features: dict[str, Any] | None = None
    reference_mode: str = "inspired"
    similarity_options: dict[str, bool] = field(default_factory=dict)
    novelty_report: dict[str, Any] | None = None
    quality_report: dict[str, Any] | None = None

    def to_api_dict(self) -> dict[str, Any]:
        """Serialize composition state for Flask JSON responses."""
        return {
            "composition_id": self.composition_id,
            "title": self.title,
            "model_id": self.model_id,
            "context": self.context_plan.to_dict(),
            "temperature": self.temperature,
            "tempo": self.context_plan.tempo_bpm,
            "duration_seconds": self.context_plan.duration_seconds,
            "suggested_key": self.context_plan.suggested_key,
            "instruments": self.instrument_assignments,
            "chord_events": [c.to_dict() for c in self.chord_events],
            "melody_events": self.melody_events,
            "bass_events": self.bass_events,
            "midi_filename": self.midi_filename,
            "mp3_filename": self.mp3_filename,
            "download_url": f"/api/download/{self.mp3_filename or self.midi_filename}",
            "reference_features": self.reference_features,
            "reference_mode": self.reference_mode,
            "novelty_report": self.novelty_report,
            "quality_report": self.quality_report,
        }


class CompositionManager:
    """Coordinates context mapping, harmony, melody, bass, evaluation, and MIDI export."""

    def __init__(
        self,
        generator: ConditionalMusicGenerator | None = None,
        outputs_dir: Path = OUTPUTS_DIR,
    ) -> None:
        self.generator = generator
        self.outputs_dir = outputs_dir
        self._compositions: dict[str, CompositionState] = {}

    def _require_generator(self) -> ConditionalMusicGenerator:
        if self.generator is None:
            raise RuntimeError("No music generation model is loaded.")
        return self.generator

    def get_composition(self, composition_id: str) -> CompositionState:
        if composition_id not in self._compositions:
            raise KeyError(f"Composition '{composition_id}' not found.")
        return self._compositions[composition_id]

    def _evaluate_candidate(
        self,
        melody_events: list[dict[str, Any]],
        chord_events: list[ChordEvent],
        suggested_key: str,
        reference_features: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        pitches = [
            int(ev["pitch"])
            for ev in melody_events
            if not ev.get("is_rest") and ev.get("pitch") is not None
        ]
        ref_pitches = (
            reference_features.get("extracted_pitches") if reference_features else None
        )
        novelty = evaluate_novelty(pitches, reference_pitches=ref_pitches)
        quality = evaluate_musical_quality(melody_events, chord_events, suggested_key)
        return novelty.to_dict(), quality.to_dict()

    def _export_state_midi(self, state: CompositionState) -> Path:
        midi_path = compose_multitrack_midi(
            melody_events=state.melody_events,
            chord_events=[c.to_dict() for c in state.chord_events],
            bass_events=state.bass_events,
            tempo_bpm=state.context_plan.tempo_bpm,
            instrument_assignments=state.instrument_assignments,
            total_steps=state.context_plan.total_steps,
            energy=state.context_plan.energy,
            genre=state.context_plan.genre,
            output_dir=self.outputs_dir,
        )
        state.midi_path = midi_path
        state.midi_filename = midi_path.name
        mp3_path = render_midi_to_mp3(midi_path)
        state.mp3_path = mp3_path
        state.mp3_filename = mp3_path.name
        return midi_path

    def create_composition(
        self,
        genre: str | None = None,
        mood: str | None = None,
        situation: str | None = None,
        energy: str | None = None,
        tempo: int | None = None,
        duration_seconds: int | None = None,
        instruments: list[str] | None = None,
        complexity: str | None = None,
        preferred_key: str | None = None,
        temperature: float | None = None,
        random_seed: int | None = None,
        reference_features: dict[str, Any] | None = None,
        reference_mode: str = "inspired",
        similarity_options: dict[str, bool] | None = None,
    ) -> CompositionState:
        """Create and evaluate a complete multi-track composition."""
        gen = self._require_generator()
        plan = map_context_to_music(
            genre=genre,
            mood=mood,
            situation=situation,
            energy=energy,
            tempo=tempo,
            duration_seconds=duration_seconds,
            instruments=instruments,
            complexity=complexity,
            preferred_key=preferred_key,
        )
        plan = apply_reference_to_plan(plan, reference_features, similarity_options)

        resolved_temp = (
            float(temperature) if temperature is not None else plan.recommended_temperature
        )
        chord_events = generate_chord_progression(plan, seed=random_seed)

        # Generate up to 2 candidates if novelty/quality check recommends retry
        best_melody: list[dict[str, Any]] = []
        best_seed: list[int] = []
        novelty_dict: dict[str, Any] = {}
        quality_dict: dict[str, Any] = {}

        for attempt in range(2):
            attempt_seed = (
                (random_seed + attempt) if random_seed is not None else None
            )
            melody_events, seed_seq = gen.generate_melody_for_chords(
                context_plan=plan,
                chord_events=chord_events,
                temperature=resolved_temp,
                random_seed=attempt_seed,
                reference_features=reference_features,
                reference_mode=reference_mode,
            )
            nov, qual = self._evaluate_candidate(
                melody_events, chord_events, plan.suggested_key, reference_features
            )
            best_melody, best_seed, novelty_dict, quality_dict = (
                melody_events,
                seed_seq,
                nov,
                qual,
            )
            if nov["passed"] and qual["passed"]:
                break

        assignments = resolve_instrument_assignments(plan.instruments)
        bass_events = (
            generate_bass_line(
                chord_events=chord_events,
                tempo_bpm=plan.tempo_bpm,
                energy=plan.energy,
                velocity=plan.dynamics_velocity,
            )
            if assignments["bass"]["enabled"]
            else []
        )

        comp_id = uuid.uuid4().hex[:12]
        title = f"{plan.mood} {plan.genre} in {plan.suggested_key}"
        state = CompositionState(
            composition_id=comp_id,
            title=title,
            context_plan=plan,
            model_id=gen.model_id,
            seed_sequence=best_seed,
            chord_events=chord_events,
            melody_events=best_melody,
            bass_events=bass_events,
            instrument_assignments=assignments,
            temperature=resolved_temp,
            midi_filename="",
            midi_path=self.outputs_dir / "pending.mid",
            reference_features=reference_features,
            reference_mode=reference_mode,
            similarity_options=similarity_options or {},
            novelty_report=novelty_dict,
            quality_report=quality_dict,
        )
        self._export_state_midi(state)
        self._compositions[comp_id] = state
        return state

    def regenerate_melody(
        self,
        composition_id: str,
        temperature: float | None = None,
        random_seed: int | None = None,
    ) -> CompositionState:
        """Regenerate ONLY the melody track while preserving chords and bass."""
        gen = self._require_generator()
        state = self.get_composition(composition_id)
        temp = float(temperature) if temperature is not None else state.temperature

        melody_events, seed_seq = gen.generate_melody_for_chords(
            context_plan=state.context_plan,
            chord_events=state.chord_events,
            temperature=temp,
            random_seed=random_seed,
            reference_features=state.reference_features,
            reference_mode=state.reference_mode,
        )
        nov, qual = self._evaluate_candidate(
            melody_events,
            state.chord_events,
            state.context_plan.suggested_key,
            state.reference_features,
        )
        state.melody_events = melody_events
        state.seed_sequence = seed_seq
        state.temperature = temp
        state.novelty_report = nov
        state.quality_report = qual
        self._export_state_midi(state)
        return state

    def regenerate_chords(
        self,
        composition_id: str,
        random_seed: int | None = None,
        preserve_melody: bool = True,
    ) -> CompositionState:
        """Regenerate the chord progression and bass line, harmonically aligning melody."""
        state = self.get_composition(composition_id)
        new_chords = generate_chord_progression(state.context_plan, seed=random_seed)
        state.chord_events = new_chords
        state.bass_events = (
            generate_bass_line(
                chord_events=new_chords,
                tempo_bpm=state.context_plan.tempo_bpm,
                energy=state.context_plan.energy,
                velocity=state.context_plan.dynamics_velocity,
            )
            if state.instrument_assignments.get("bass", {}).get("enabled", False)
            else []
        )
        if preserve_melody:
            scale_pcs = get_scale_pitch_classes(state.context_plan.suggested_key)
            state.melody_events = snap_melody_to_chords(
                state.melody_events, new_chords, scale_pcs
            )
        self._export_state_midi(state)
        return state

    def regenerate_bass(
        self,
        composition_id: str,
        energy: str | None = None,
    ) -> CompositionState:
        """Regenerate ONLY the bass track while preserving melody and chords."""
        state = self.get_composition(composition_id)
        target_energy = energy or state.context_plan.energy
        state.bass_events = generate_bass_line(
            chord_events=state.chord_events,
            tempo_bpm=state.context_plan.tempo_bpm,
            energy=target_energy,
            velocity=state.context_plan.dynamics_velocity,
        )
        self._export_state_midi(state)
        return state

    def update_composition(
        self,
        composition_id: str,
        tempo: int | None = None,
        instruments: list[str] | None = None,
        energy: str | None = None,
    ) -> CompositionState:
        """Update tempo, instruments, or energy on an existing composition."""
        state = self.get_composition(composition_id)
        updated_plan = map_context_to_music(
            genre=state.context_plan.genre,
            mood=state.context_plan.mood,
            situation=state.context_plan.situation,
            energy=energy or state.context_plan.energy,
            tempo=tempo if tempo is not None else state.context_plan.tempo_bpm,
            duration_seconds=state.context_plan.duration_seconds,
            instruments=(
                instruments
                if instruments is not None
                else state.context_plan.instruments
            ),
            complexity=state.context_plan.complexity,
            preferred_key=state.context_plan.suggested_key,
        )

        step_seconds = (60.0 / float(updated_plan.tempo_bpm)) * BEATS_PER_STEP
        for ev in state.melody_events:
            s_step = int(ev.get("start_step", 0))
            d_steps = int(ev.get("duration_steps", 1))
            ev["start_time"] = round(s_step * step_seconds, 4)
            ev["duration"] = round(
                d_steps * step_seconds * (1.0 if ev.get("is_rest") else 0.85), 4
            )

        rescaled_chords: list[ChordEvent] = []
        for ch in state.chord_events:
            rescaled_chords.append(
                replace(
                    ch,
                    start_time=round(ch.start_step * step_seconds, 4),
                    duration=round(ch.duration_steps * step_seconds * 0.95, 4),
                )
            )
        state.chord_events = rescaled_chords
        state.context_plan = updated_plan
        state.instrument_assignments = resolve_instrument_assignments(
            updated_plan.instruments
        )
        state.bass_events = (
            generate_bass_line(
                chord_events=state.chord_events,
                tempo_bpm=updated_plan.tempo_bpm,
                energy=updated_plan.energy,
                velocity=updated_plan.dynamics_velocity,
            )
            if state.instrument_assignments["bass"]["enabled"]
            else []
        )
        self._export_state_midi(state)
        return state
