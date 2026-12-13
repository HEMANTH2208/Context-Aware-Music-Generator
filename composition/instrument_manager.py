"""General MIDI instrument program mapping for multi-track compositions."""

from __future__ import annotations

from typing import Any

# General MIDI program numbers (0-indexed)
GM_PROGRAMS: dict[str, int] = {
    "Piano": 0,         # Acoustic Grand Piano
    "Guitar": 24,       # Acoustic Guitar (Nylon)
    "Strings": 48,      # String Ensemble 1
    "Synthesizer": 80,  # Lead 1 (Square)
    "Bass": 32,         # Acoustic Bass
}


def resolve_instrument_assignments(
    selected_instruments: list[str],
) -> dict[str, Any]:
    """Assign concrete GM programs to Melody, Chords, Bass, and optional Percussion."""
    normalized = [inst.strip().title() for inst in selected_instruments if inst.strip()]
    use_percussion = "Percussion" in normalized
    melodic = [inst for inst in normalized if inst in GM_PROGRAMS and inst != "Bass"]

    melody_inst = melodic[0] if melodic else "Piano"
    chords_inst = melodic[1] if len(melodic) > 1 else ("Strings" if melody_inst != "Strings" else "Piano")
    bass_inst = "Bass"

    return {
        "melody": {"name": melody_inst, "program": GM_PROGRAMS[melody_inst]},
        "chords": {"name": chords_inst, "program": GM_PROGRAMS[chords_inst]},
        "bass": {"name": bass_inst, "program": GM_PROGRAMS[bass_inst]},
        "percussion": {"enabled": use_percussion},
    }
