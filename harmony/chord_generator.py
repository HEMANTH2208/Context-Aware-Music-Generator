"""Rule-based chord progression generator using music theory and music21."""

from __future__ import annotations

import logging
import random
from dataclasses import asdict, dataclass
from typing import Any

import pretty_midi

from config import BEATS_PER_STEP
from context.condition_encoder import encode_chord_symbol
from context.context_mapper import MusicalContextPlan

logger = logging.getLogger(__name__)

STEPS_PER_MEASURE: int = 8  # 4/4 time at half-beat (eighth-note) steps

MAJOR_TEMPLATES: dict[str, list[list[str]]] = {
    "basic": [
        ["I", "V", "vi", "IV"],
        ["I", "IV", "V", "I"],
        ["I", "vi", "IV", "V"],
    ],
    "moderate": [
        ["I", "V", "vi", "iii", "IV", "I", "IV", "V"],
        ["I", "IV", "vi", "V"],
        ["vi", "IV", "I", "V"],
    ],
    "rich": [
        ["ii", "V", "I", "vi"],
        ["I", "iii", "IV", "iv"],
        ["I", "V", "vi", "vii°"],
    ],
}

MINOR_TEMPLATES: dict[str, list[list[str]]] = {
    "basic": [
        ["i", "VI", "III", "VII"],
        ["i", "iv", "v", "i"],
        ["i", "VI", "iv", "v"],
    ],
    "moderate": [
        ["i", "VII", "VI", "V"],
        ["i", "iv", "VII", "III"],
        ["i", "VI", "III", "VII"],
    ],
    "rich": [
        ["i", "ii°", "V", "i"],
        ["i", "iv", "VI", "V"],
        ["i", "VII", "VI", "ii°"],
    ],
}

PITCH_CLASS_TO_NAME: tuple[str, ...] = (
    "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"
)

KEY_ROOT_MAP: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

MAJOR_SCALE_INTERVALS: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE_INTERVALS: tuple[int, ...] = (0, 2, 3, 5, 7, 8, 10)

ROMAN_DEGREE_MAP: dict[str, tuple[int, str]] = {
    "I": (0, "maj"), "i": (0, "min"),
    "ii": (1, "min"), "ii°": (1, "dim"), "II": (1, "maj"),
    "iii": (2, "min"), "III": (2, "maj"),
    "IV": (3, "maj"), "iv": (3, "min"),
    "V": (4, "maj"), "v": (4, "min"),
    "vi": (5, "min"), "VI": (5, "maj"),
    "vii°": (6, "dim"), "VII": (6, "maj"),
}


@dataclass(frozen=True)
class ChordEvent:
    """A timed chord block aligned to measures and steps."""

    symbol: str
    roman_numeral: str
    root_name: str
    quality: str
    chord_id: int
    pitches: list[int]
    pitch_classes: list[int]
    start_step: int
    duration_steps: int
    start_time: float
    duration: float
    measure: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_key_string(key_str: str) -> tuple[int, str]:
    """Parse a key string such as 'C major' or 'D minor' into (root_pc, tonality)."""
    parts = key_str.strip().split()
    root_str = parts[0] if parts else "C"
    root_norm = root_str[0].upper() + root_str[1:] if len(root_str) > 1 else root_str.upper()
    root_pc = KEY_ROOT_MAP.get(root_norm, 0)
    tonality = "minor" if len(parts) > 1 and "min" in parts[1].lower() else "major"
    return root_pc, tonality


def get_scale_pitch_classes(key_str: str) -> set[int]:
    """Return the set of pitch classes (0-11) belonging to the given key."""
    try:
        from music21 import key as m21_key

        root_str, tonality = key_str.strip().split()[0], (
            "minor" if "minor" in key_str.lower() else "major"
        )
        k = m21_key.Key(root_str, tonality)
        return {p.pitchClass for p in k.getScale().getPitches()}
    except Exception:
        root_pc, tonality = parse_key_string(key_str)
        intervals = MINOR_SCALE_INTERVALS if tonality == "minor" else MAJOR_SCALE_INTERVALS
        return {(root_pc + iv) % 12 for iv in intervals}


def _build_chord_pitches(
    root_pc: int,
    quality: str,
    chord_characteristics: str,
    octave_base: int = 48,
) -> list[int]:
    """Construct MIDI pitches for a chord in a warm mid-register (C3-B4)."""
    if quality == "min":
        intervals = [0, 3, 7]
    elif quality == "dim":
        intervals = [0, 3, 6]
    else:
        intervals = [0, 4, 7]

    if chord_characteristics == "sevenths":
        intervals.append(10 if quality in ("min", "dim") else 11)
    elif chord_characteristics == "suspended" and quality == "maj":
        intervals = [0, 2, 7]

    return [octave_base + root_pc + iv for iv in intervals]


def _roman_to_chord_spec(
    roman: str,
    key_str: str,
    chord_characteristics: str,
) -> tuple[str, str, str, list[int]]:
    """Convert a Roman numeral in key_str to (symbol, root_name, quality, pitches)."""
    root_pc, tonality = parse_key_string(key_str)
    intervals = MINOR_SCALE_INTERVALS if tonality == "minor" else MAJOR_SCALE_INTERVALS
    degree_idx, quality = ROMAN_DEGREE_MAP.get(roman, (0, "maj"))
    chord_root_pc = (root_pc + intervals[degree_idx]) % 12
    root_name = PITCH_CLASS_TO_NAME[chord_root_pc]

    suffix = ""
    if quality == "min":
        suffix = "m"
    elif quality == "dim":
        suffix = "dim"
    if chord_characteristics == "sevenths":
        suffix += "7" if quality != "maj" else "maj7"
    elif chord_characteristics == "suspended" and quality == "maj":
        suffix = "sus2"

    symbol = f"{root_name}{suffix}"
    pitches = _build_chord_pitches(chord_root_pc, quality, chord_characteristics)
    return symbol, root_name, quality, pitches


GENRE_PROGRESSION_OVERRIDES: dict[str, dict[str, list[list[str]]]] = {
    "Jazz": {
        "major": [["ii", "V", "I", "vi"], ["iii", "vi", "ii", "V"]],
        "minor": [["i", "ii°", "V", "i"], ["i", "iv", "VII", "III"]],
    },
    "Cinematic": {
        "major": [["I", "V", "vi", "IV"], ["I", "iii", "IV", "V"]],
        "minor": [["i", "VI", "III", "VII"], ["i", "iv", "VI", "V"]],
    },
    "Ambient": {
        "major": [["I", "IV", "I", "V"]],
        "minor": [["i", "VI", "i", "VII"]],
    },
    "Pop": {
        "major": [["I", "V", "vi", "IV"], ["vi", "IV", "I", "V"]],
        "minor": [["i", "VI", "III", "VII"], ["i", "VII", "VI", "V"]],
    },
    "Electronic": {
        "major": [["I", "vi", "IV", "V"]],
        "minor": [["i", "VII", "VI", "VII"], ["i", "iv", "VI", "V"]],
    },
}


def generate_chord_progression(
    context_plan: MusicalContextPlan,
    seed: int | None = None,
) -> list[ChordEvent]:
    """Generate a genre-, mood-, and measure-aligned chord progression."""
    rng = random.Random(seed)
    genre_map = GENRE_PROGRESSION_OVERRIDES.get(context_plan.genre)
    if genre_map and context_plan.tonality in genre_map:
        candidates = genre_map[context_plan.tonality]
    else:
        templates_map = (
            MINOR_TEMPLATES if context_plan.tonality == "minor" else MAJOR_TEMPLATES
        )
        candidates = templates_map.get(
            context_plan.harmony_complexity, templates_map["moderate"]
        )
    template = rng.choice(candidates)

    step_seconds = (60.0 / float(context_plan.tempo_bpm)) * BEATS_PER_STEP
    total_steps = context_plan.total_steps

    # Ambient holds chords across 2 measures (16 steps); High energy changes faster (4-8 steps)
    if context_plan.genre == "Ambient":
        chord_span_steps = STEPS_PER_MEASURE * 2
    elif context_plan.energy == "High" and context_plan.genre in ("Electronic", "Pop", "Jazz"):
        chord_span_steps = STEPS_PER_MEASURE // 2
    else:
        chord_span_steps = STEPS_PER_MEASURE
    events: list[ChordEvent] = []
    step = 0
    measure = 1
    idx = 0

    while step < total_steps:
        roman = template[idx % len(template)]
        duration_steps = min(chord_span_steps, total_steps - step)
        symbol, root_name, quality, pitches = _roman_to_chord_spec(
            roman=roman,
            key_str=context_plan.suggested_key,
            chord_characteristics=context_plan.chord_characteristics,
        )
        chord_id = encode_chord_symbol(root_name, quality)
        pitch_classes = sorted({p % 12 for p in pitches})

        events.append(
            ChordEvent(
                symbol=symbol,
                roman_numeral=roman,
                root_name=root_name,
                quality=quality,
                chord_id=chord_id,
                pitches=pitches,
                pitch_classes=pitch_classes,
                start_step=step,
                duration_steps=duration_steps,
                start_time=round(step * step_seconds, 4),
                duration=round(duration_steps * step_seconds * 0.95, 4),
                measure=measure,
            )
        )
        step += duration_steps
        measure += 1
        idx += 1

    return events
