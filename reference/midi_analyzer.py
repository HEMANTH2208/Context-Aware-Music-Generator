"""MIDI reference file analyzer extracting actual note events and musical metadata."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pretty_midi

from tokenization.remi_tokenizer import REMITokenizer

logger = logging.getLogger(__name__)


def analyze_midi_reference(file_path: Path) -> dict[str, Any]:
    """Extract actual symbolic note events, REMI tokens, tempo, key, and instruments."""
    tokenizer = REMITokenizer()
    note_events, raw_tempo = tokenizer.extract_note_events_from_midi(
        file_path, max_notes=160
    )
    if not note_events:
        raise ValueError("Reference MIDI file contains no valid non-drum notes.")

    midi = pretty_midi.PrettyMIDI(str(file_path))
    pitches = [ev.pitch for ev in note_events]
    duration_sec = max(float(midi.get_end_time()), 1.0)
    notes_per_sec = len(note_events) / duration_sec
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

    remi_tokens = tokenizer.notes_to_remi_tokens(
        note_events, tempo_bpm=raw_tempo, max_bars=4
    )[:96]

    return {
        "source_type": "midi",
        "transcription_method": "symbolic_midi_parse",
        "filename": file_path.name,
        "tempo_bpm": int(round(max(60.0, min(160.0, raw_tempo)))),
        "raw_tempo_bpm": round(raw_tempo, 1),
        "estimated_key": estimated_key,
        "pitch_range": [int(min(pitches)), int(max(pitches))],
        "note_density": normalized_density,
        "energy_level": energy_level,
        "rhythmic_feel": rhythmic_feel,
        "chord_summary": chord_symbols[:6],
        "instruments": instruments[:6],
        "note_count": len(note_events),
        "duration_seconds": round(duration_sec, 2),
        "extracted_pitches": pitches[:96],
        "remi_tokens": remi_tokens,
        "warnings": [],
    }
