"""Chord-aware bass line generator."""

from __future__ import annotations

from typing import Any

import pretty_midi

from config import BEATS_PER_STEP
from harmony.chord_generator import ChordEvent


def generate_bass_line(
    chord_events: list[ChordEvent],
    tempo_bpm: int,
    energy: str = "Medium",
    velocity: int = 84,
) -> list[dict[str, Any]]:
    """Generate a chord-root/fifth bass line aligned with chord measures."""
    step_seconds = (60.0 / float(tempo_bpm)) * BEATS_PER_STEP
    bass_events: list[dict[str, Any]] = []

    for chord in chord_events:
        if not chord.pitches:
            continue
        # Place bass root in octave 2-3 (MIDI 36..47)
        root_pc = chord.pitches[0] % 12
        bass_root = 36 + root_pc
        bass_fifth = bass_root + 7 if bass_root + 7 <= 52 else bass_root - 5

        if energy == "Low":
            # Whole-measure sustained root
            bass_events.append(
                {
                    "pitch": bass_root,
                    "note_name": pretty_midi.note_number_to_name(bass_root),
                    "start_step": chord.start_step,
                    "duration_steps": chord.duration_steps,
                    "start_time": round(chord.start_step * step_seconds, 4),
                    "duration": round(chord.duration_steps * step_seconds * 0.92, 4),
                    "velocity": max(55, velocity - 6),
                    "is_rest": False,
                }
            )
        elif energy == "High":
            # Driving quarter-note (2-step) root/fifth pulse
            offset = 0
            beat_idx = 0
            while offset < chord.duration_steps:
                dur_steps = min(2, chord.duration_steps - offset)
                pitch = bass_root if beat_idx % 2 == 0 else bass_fifth
                step_pos = chord.start_step + offset
                bass_events.append(
                    {
                        "pitch": pitch,
                        "note_name": pretty_midi.note_number_to_name(pitch),
                        "start_step": step_pos,
                        "duration_steps": dur_steps,
                        "start_time": round(step_pos * step_seconds, 4),
                        "duration": round(dur_steps * step_seconds * 0.85, 4),
                        "velocity": min(110, velocity + 4),
                        "is_rest": False,
                    }
                )
                offset += dur_steps
                beat_idx += 1
        else:
            # Medium: half-measure root -> fifth
            half = max(1, chord.duration_steps // 2)
            first_steps = half
            second_steps = chord.duration_steps - half
            bass_events.append(
                {
                    "pitch": bass_root,
                    "note_name": pretty_midi.note_number_to_name(bass_root),
                    "start_step": chord.start_step,
                    "duration_steps": first_steps,
                    "start_time": round(chord.start_step * step_seconds, 4),
                    "duration": round(first_steps * step_seconds * 0.90, 4),
                    "velocity": velocity,
                    "is_rest": False,
                }
            )
            if second_steps > 0:
                step_pos = chord.start_step + first_steps
                bass_events.append(
                    {
                        "pitch": bass_fifth,
                        "note_name": pretty_midi.note_number_to_name(bass_fifth),
                        "start_step": step_pos,
                        "duration_steps": second_steps,
                        "start_time": round(step_pos * step_seconds, 4),
                        "duration": round(second_steps * step_seconds * 0.90, 4),
                        "velocity": max(55, velocity - 4),
                        "is_rest": False,
                    }
                )

    return bass_events
