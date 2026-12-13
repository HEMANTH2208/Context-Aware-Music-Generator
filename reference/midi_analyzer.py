"""MIDI reference file analyzer using pretty_midi and music21."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pretty_midi

logger = logging.getLogger(__name__)


def analyze_midi_reference(file_path: Path) -> dict[str, Any]:
    """Extract tempo, key, pitch range, note density, and instruments from a MIDI file."""
    midi = pretty_midi.PrettyMIDI(str(file_path))
    all_notes = [
        note
        for inst in midi.instruments
        if not inst.is_drum
        for note in inst.notes
    ]
    if not all_notes:
        raise ValueError("Reference MIDI file contains no non-drum notes.")

    # Tempo estimation
    tempo_bpm = 110.0
    try:
        _, tempi = midi.get_tempo_changes()
        if len(tempi) > 0 and tempi[0] > 0:
            tempo_bpm = float(tempi[0])
        else:
            est = float(midi.estimate_tempo())
            if 40.0 <= est <= 240.0:
                tempo_bpm = est
    except Exception:
        pass

    pitches = [n.pitch for n in all_notes]
    duration_sec = max(float(midi.get_end_time()), 1.0)
    notes_per_sec = len(all_notes) / duration_sec
    normalized_density = max(0.40, min(0.95, round(notes_per_sec / 6.0, 2)))

    if normalized_density < 0.55:
        rhythmic_feel = "sparse"
        energy_level = "Low"
    elif normalized_density < 0.78:
        rhythmic_feel = "flowing"
        energy_level = "Medium"
    else:
        rhythmic_feel = "steady"
        energy_level = "High"

    # Key and chord extraction via music21
    estimated_key = "C major"
    chord_symbols: list[str] = []
    try:
        from music21 import converter

        score = converter.parse(str(file_path))
        key_obj = score.analyze("key")
        estimated_key = f"{key_obj.tonic.name} {key_obj.mode}"
        chordified = score.chordify()
        for c in chordified.recurse().getElementsByClass("Chord")[:8]:
            chord_symbols.append(c.pitchedCommonName)
    except Exception as exc:
        logger.warning("music21 key/chord analysis fallback for %s: %s", file_path.name, exc)

    instruments = [
        (inst.name.strip() or f"Program {inst.program}")
        for inst in midi.instruments
        if not inst.is_drum and inst.notes
    ]

    return {
        "source_type": "midi",
        "filename": file_path.name,
        "tempo_bpm": int(round(max(60.0, min(160.0, tempo_bpm)))),
        "raw_tempo_bpm": round(tempo_bpm, 1),
        "estimated_key": estimated_key,
        "pitch_range": [int(min(pitches)), int(max(pitches))],
        "note_density": normalized_density,
        "energy_level": energy_level,
        "rhythmic_feel": rhythmic_feel,
        "chord_summary": chord_symbols[:6],
        "instruments": instruments[:6],
        "note_count": len(all_notes),
        "duration_seconds": round(duration_sec, 2),
    }
