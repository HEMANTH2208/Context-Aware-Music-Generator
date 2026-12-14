"""Multi-track MIDI composer combining Melody, Chords, Bass, and optional Percussion."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pretty_midi

from config import BEATS_PER_STEP, OUTPUTS_DIR

logger = logging.getLogger(__name__)


def _build_percussion_track(
    total_steps: int,
    tempo_bpm: int,
    energy: str = "Medium",
) -> pretty_midi.Instrument:
    """Create a measure-aligned drum track (Kick=36, Snare=38, Closed Hat=42)."""
    step_seconds = (60.0 / float(tempo_bpm)) * BEATS_PER_STEP
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Percussion")

    for step in range(total_steps):
        pos_in_measure = step % 8
        t = step * step_seconds
        dur = step_seconds * 0.5

        if pos_in_measure in (0, 4):
            drums.notes.append(pretty_midi.Note(velocity=90, pitch=36, start=t, end=t + dur))
        if pos_in_measure in (2, 6):
            drums.notes.append(pretty_midi.Note(velocity=82, pitch=38, start=t, end=t + dur))
        if energy == "High" or pos_in_measure % 2 == 0:
            drums.notes.append(pretty_midi.Note(velocity=60, pitch=42, start=t, end=t + dur))

    return drums


def compose_multitrack_midi(
    melody_events: list[dict[str, Any]],
    chord_events: list[dict[str, Any]],
    bass_events: list[dict[str, Any]],
    tempo_bpm: int,
    instrument_assignments: dict[str, Any],
    total_steps: int,
    energy: str = "Medium",
    genre: str = "Folk",
    output_dir: Path = OUTPUTS_DIR,
    filename: str | None = None,
) -> Path:
    """Assemble Melody, Chords, Bass, and optional Percussion into a verified MIDI file."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=float(tempo_bpm))

    # Track 1: Melody
    mel_cfg = instrument_assignments["melody"]
    melody_inst = pretty_midi.Instrument(
        program=int(mel_cfg["program"]), name=f"Melody ({mel_cfg['name']})"
    )
    for ev in melody_events:
        if ev.get("is_rest") or ev.get("pitch") is None:
            continue
        start = float(ev["start_time"])
        end = start + float(ev["duration"])
        if end > start:
            melody_inst.notes.append(
                pretty_midi.Note(
                    velocity=int(ev.get("velocity", 90)),
                    pitch=int(ev["pitch"]),
                    start=start,
                    end=end,
                )
            )
    if melody_inst.notes:
        midi.instruments.append(melody_inst)

    # Track 2: Chords (genre-aware voicing / arpeggiation)
    chord_cfg = instrument_assignments["chords"]
    chords_inst = pretty_midi.Instrument(
        program=int(chord_cfg["program"]), name=f"Chords ({chord_cfg['name']})"
    )
    step_sec = (60.0 / float(tempo_bpm)) * BEATS_PER_STEP
    for ch in chord_events:
        start = float(ch["start_time"])
        dur = float(ch["duration"])
        end = start + dur
        pitches = [int(p) for p in ch.get("pitches", [])]
        if end <= start or not pitches:
            continue

        if genre in ("Classical", "Electronic") and dur >= step_sec * 3:
            # Arpeggiated pattern across the chord duration
            arp_step = step_sec if genre == "Electronic" else step_sec * 1.5
            t = start
            idx = 0
            while t + 0.05 < end:
                p = pitches[idx % len(pitches)]
                n_end = min(end, t + arp_step * 0.9)
                chords_inst.notes.append(
                    pretty_midi.Note(velocity=68, pitch=p, start=t, end=n_end)
                )
                t += arp_step
                idx += 1
        elif genre == "Jazz" and dur >= step_sec * 4:
            # Syncopated two-hit comping
            hit1_end = min(end, start + dur * 0.4)
            hit2_start = start + dur * 0.5
            hit2_end = min(end, hit2_start + dur * 0.42)
            for p in pitches:
                chords_inst.notes.append(pretty_midi.Note(velocity=70, pitch=p, start=start, end=hit1_end))
                if hit2_end > hit2_start:
                    chords_inst.notes.append(pretty_midi.Note(velocity=64, pitch=p, start=hit2_start, end=hit2_end))
        elif genre == "Pop" and energy in ("Medium", "High") and dur >= step_sec * 4:
            # Quarter-note rhythmic chord pulse
            beat_sec = 60.0 / float(tempo_bpm)
            t = start
            while t + 0.05 < end:
                n_end = min(end, t + beat_sec * 0.85)
                for p in pitches:
                    chords_inst.notes.append(pretty_midi.Note(velocity=68, pitch=p, start=t, end=n_end))
                t += beat_sec
        else:
            # Sustained pad / strummed voicing (Cinematic, Ambient, Folk)
            for p in pitches:
                chords_inst.notes.append(
                    pretty_midi.Note(velocity=66, pitch=p, start=start, end=end)
                )
    if chords_inst.notes:
        midi.instruments.append(chords_inst)

    # Track 3: Bass
    bass_cfg = instrument_assignments["bass"]
    bass_inst = pretty_midi.Instrument(
        program=int(bass_cfg["program"]), name=f"Bass ({bass_cfg['name']})"
    )
    for bv in bass_events:
        if bv.get("is_rest") or bv.get("pitch") is None:
            continue
        start = float(bv["start_time"])
        end = start + float(bv["duration"])
        if end > start:
            bass_inst.notes.append(
                pretty_midi.Note(
                    velocity=int(bv.get("velocity", 84)),
                    pitch=int(bv["pitch"]),
                    start=start,
                    end=end,
                )
            )
    if bass_inst.notes:
        midi.instruments.append(bass_inst)

    # Track 4: Optional Percussion (only if enabled and non-empty)
    if instrument_assignments.get("percussion", {}).get("enabled", False):
        drums = _build_percussion_track(total_steps, tempo_bpm, energy=energy)
        if drums.notes:
            midi.instruments.append(drums)

    if not midi.instruments:
        raise ValueError("Cannot export composition with zero non-empty tracks.")

    output_dir.mkdir(parents=True, exist_ok=True)
    if filename is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"composition_{stamp}_{uuid.uuid4().hex[:8]}.mid"
    out_path = output_dir / filename
    midi.write(str(out_path))

    # Verify exported MIDI can be reopened and parsed
    reopened = pretty_midi.PrettyMIDI(str(out_path))
    if len(reopened.instruments) != len(midi.instruments):
        raise RuntimeError("Exported multi-track MIDI track count verification failed.")

    logger.info(
        "Exported %d-track composition (%d BPM) -> %s",
        len(reopened.instruments),
        tempo_bpm,
        out_path,
    )
    return out_path
