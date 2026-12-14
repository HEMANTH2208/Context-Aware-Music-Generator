"""Translates high-level musical context (genre, mood, situation, energy) into musical parameters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from config import (
    BEATS_PER_STEP,
    DEFAULT_TEMPO,
    MAX_PITCH,
    MAX_TEMPO,
    MIN_PITCH,
    MIN_TEMPO,
)

SUPPORTED_GENRES: tuple[str, ...] = (
    "Folk",
    "Classical",
    "Jazz",
    "Pop",
    "Cinematic",
    "Ambient",
    "Electronic",
)

# Nottingham MIDI dataset is predominantly traditional folk tunes.
DATASET_LEARNED_GENRES: frozenset[str] = frozenset({"Folk"})

SUPPORTED_MOODS: tuple[str, ...] = (
    "Happy",
    "Sad",
    "Calm",
    "Romantic",
    "Mysterious",
    "Tense",
    "Energetic",
    "Emotional",
)

SUPPORTED_SITUATIONS: tuple[str, ...] = (
    "General background music",
    "Relaxation",
    "Study",
    "Cafe background",
    "Gaming",
    "Adventure",
    "Emotional film scene",
    "Celebration",
    "Meditation",
    "Travel",
)

SUPPORTED_ENERGY_LEVELS: tuple[str, ...] = ("Low", "Medium", "High")
SUPPORTED_COMPLEXITY_LEVELS: tuple[str, ...] = ("Simple", "Moderate", "Complex")
SUPPORTED_INSTRUMENTS: tuple[str, ...] = (
    "Piano",
    "Guitar",
    "Strings",
    "Synthesizer",
    "Bass",
    "Percussion",
)

DEFAULT_DURATION_SECONDS: int = 30
MIN_DURATION_SECONDS: int = 10
MAX_DURATION_SECONDS: int = 180

# Centralized, transparent mapping tables
GENRE_DEFAULTS: dict[str, dict[str, Any]] = {
    "Folk": {
        "tempo": 110,
        "key": "G major",
        "chord_characteristics": "triads",
        "rhythmic_feel": "flowing",
        "pitch_range": (55, 81),
        "default_instruments": ["Guitar", "Piano", "Bass"],
    },
    "Classical": {
        "tempo": 96,
        "key": "C major",
        "chord_characteristics": "triads",
        "rhythmic_feel": "flowing",
        "pitch_range": (52, 84),
        "default_instruments": ["Piano", "Strings", "Bass"],
    },
    "Jazz": {
        "tempo": 115,
        "key": "F major",
        "chord_characteristics": "sevenths",
        "rhythmic_feel": "syncopated",
        "pitch_range": (52, 81),
        "default_instruments": ["Piano", "Bass", "Percussion"],
    },
    "Pop": {
        "tempo": 118,
        "key": "C major",
        "chord_characteristics": "triads",
        "rhythmic_feel": "steady",
        "pitch_range": (55, 82),
        "default_instruments": ["Piano", "Guitar", "Bass", "Percussion"],
    },
    "Cinematic": {
        "tempo": 78,
        "key": "D minor",
        "chord_characteristics": "suspended",
        "rhythmic_feel": "flowing",
        "pitch_range": (50, 84),
        "default_instruments": ["Strings", "Piano", "Bass"],
    },
    "Ambient": {
        "tempo": 68,
        "key": "A minor",
        "chord_characteristics": "suspended",
        "rhythmic_feel": "sparse",
        "pitch_range": (52, 79),
        "default_instruments": ["Synthesizer", "Strings", "Bass"],
    },
    "Electronic": {
        "tempo": 124,
        "key": "E minor",
        "chord_characteristics": "triads",
        "rhythmic_feel": "steady",
        "pitch_range": (53, 83),
        "default_instruments": ["Synthesizer", "Bass", "Percussion"],
    },
}

MOOD_PROFILES: dict[str, dict[str, Any]] = {
    "Happy": {"tonality": "major", "key": "C major", "density_mod": 0.08, "velocity": 96},
    "Sad": {"tonality": "minor", "key": "A minor", "density_mod": -0.10, "velocity": 74},
    "Calm": {"tonality": "major", "key": "F major", "density_mod": -0.15, "velocity": 70},
    "Romantic": {"tonality": "major", "key": "G major", "density_mod": -0.02, "velocity": 82},
    "Mysterious": {"tonality": "minor", "key": "D minor", "density_mod": -0.08, "velocity": 78},
    "Tense": {"tonality": "minor", "key": "E minor", "density_mod": 0.05, "velocity": 95},
    "Energetic": {"tonality": "major", "key": "D major", "density_mod": 0.15, "velocity": 106},
    "Emotional": {"tonality": "minor", "key": "D minor", "density_mod": -0.05, "velocity": 84},
}

SITUATION_PROFILES: dict[str, dict[str, Any]] = {
    "General background music": {"energy": "Medium", "tempo_bias": 0},
    "Relaxation": {"energy": "Low", "tempo_bias": -15},
    "Study": {"energy": "Low", "tempo_bias": -12},
    "Cafe background": {"energy": "Medium", "tempo_bias": -4},
    "Gaming": {"energy": "High", "tempo_bias": 14},
    "Adventure": {"energy": "High", "tempo_bias": 12},
    "Emotional film scene": {"energy": "Low", "tempo_bias": -14},
    "Celebration": {"energy": "High", "tempo_bias": 16},
    "Meditation": {"energy": "Low", "tempo_bias": -20},
    "Travel": {"energy": "Medium", "tempo_bias": 6},
}

ENERGY_PROFILES: dict[str, dict[str, Any]] = {
    "Low": {"base_density": 0.58, "velocity_mod": -10, "tempo_mod": -8},
    "Medium": {"base_density": 0.75, "velocity_mod": 0, "tempo_mod": 0},
    "High": {"base_density": 0.90, "velocity_mod": 10, "tempo_mod": 10},
}

COMPLEXITY_PROFILES: dict[str, dict[str, Any]] = {
    "Simple": {"harmony_complexity": "basic", "temperature": 0.65},
    "Moderate": {"harmony_complexity": "moderate", "temperature": 0.80},
    "Complex": {"harmony_complexity": "rich", "temperature": 1.00},
}


@dataclass(frozen=True)
class MusicalContextPlan:
    """Resolved musical parameters derived from user context preferences."""

    genre: str
    mood: str
    situation: str
    energy: str
    complexity: str
    tempo_bpm: int
    duration_seconds: int
    total_steps: int
    suggested_key: str
    tonality: str
    chord_characteristics: str
    harmony_complexity: str
    note_density: float
    pitch_range: tuple[int, int]
    rhythmic_feel: str
    dynamics_velocity: int
    recommended_temperature: float
    instruments: list[str]
    limitations: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize plan to a JSON-compatible dictionary."""
        data = asdict(self)
        data["pitch_range"] = list(self.pitch_range)
        return data


def _normalize_choice(
    value: str | None,
    allowed: tuple[str, ...],
    default: str,
    field_name: str,
) -> str:
    """Case-insensitively match an optional user choice against allowed values."""
    if value is None or str(value).strip() == "":
        return default
    cleaned = str(value).strip().lower()
    for option in allowed:
        if option.lower() == cleaned:
            return option
    raise ValueError(
        f"Unsupported {field_name}: '{value}'. Allowed values: {', '.join(allowed)}"
    )


def map_context_to_music(
    genre: str | None = None,
    mood: str | None = None,
    situation: str | None = None,
    energy: str | None = None,
    tempo: int | None = None,
    duration_seconds: int | None = None,
    instruments: list[str] | None = None,
    complexity: str | None = None,
    preferred_key: str | None = None,
) -> MusicalContextPlan:
    """Translate optional high-level user preferences into a validated MusicalContextPlan."""
    resolved_genre = _normalize_choice(genre, SUPPORTED_GENRES, "Folk", "genre")
    resolved_mood = _normalize_choice(mood, SUPPORTED_MOODS, "Calm", "mood")
    resolved_situation = _normalize_choice(
        situation, SUPPORTED_SITUATIONS, "General background music", "situation"
    )
    sit_profile = SITUATION_PROFILES[resolved_situation]
    resolved_energy = _normalize_choice(
        energy, SUPPORTED_ENERGY_LEVELS, sit_profile["energy"], "energy"
    )
    resolved_complexity = _normalize_choice(
        complexity, SUPPORTED_COMPLEXITY_LEVELS, "Moderate", "complexity"
    )

    genre_cfg = GENRE_DEFAULTS[resolved_genre]
    mood_cfg = MOOD_PROFILES[resolved_mood]
    energy_cfg = ENERGY_PROFILES[resolved_energy]
    comp_cfg = COMPLEXITY_PROFILES[resolved_complexity]

    if tempo is not None:
        if isinstance(tempo, bool) or not isinstance(tempo, int):
            raise ValueError("tempo must be an integer BPM value.")
        if tempo < MIN_TEMPO or tempo > MAX_TEMPO:
            raise ValueError(
                f"tempo must be between {MIN_TEMPO} and {MAX_TEMPO} BPM, got {tempo}."
            )
        resolved_tempo = tempo
    else:
        raw_tempo = genre_cfg["tempo"] + sit_profile["tempo_bias"] + energy_cfg["tempo_mod"]
        resolved_tempo = max(MIN_TEMPO, min(MAX_TEMPO, int(raw_tempo)))

    if duration_seconds is not None:
        if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, int):
            raise ValueError("duration_seconds must be an integer.")
        if duration_seconds < MIN_DURATION_SECONDS or duration_seconds > MAX_DURATION_SECONDS:
            raise ValueError(
                f"duration_seconds must be between {MIN_DURATION_SECONDS} and {MAX_DURATION_SECONDS}."
            )
        resolved_duration = duration_seconds
    else:
        resolved_duration = DEFAULT_DURATION_SECONDS

    step_seconds = (60.0 / float(resolved_tempo)) * BEATS_PER_STEP
    total_steps = max(16, int(round(resolved_duration / step_seconds)))

    if preferred_key and preferred_key.strip():
        suggested_key = preferred_key.strip()
        tonality = "minor" if "minor" in suggested_key.lower() else "major"
    else:
        tonality = mood_cfg["tonality"]
        # Combine genre root with mood tonality so different genres/moods get distinct keys
        genre_root = genre_cfg["key"].split()[0]
        mood_root = mood_cfg["key"].split()[0]
        chosen_root = genre_root if resolved_genre != "Folk" else mood_root
        suggested_key = f"{chosen_root} {tonality}"

    note_density = max(
        0.40, min(0.95, round(energy_cfg["base_density"] + mood_cfg["density_mod"], 2))
    )
    velocity = max(
        60, min(115, int(mood_cfg["velocity"] + energy_cfg["velocity_mod"]))
    )

    low_p, high_p = genre_cfg["pitch_range"]
    pitch_range = (max(MIN_PITCH, low_p), min(MAX_PITCH, high_p))

    if instruments is not None and len(instruments) > 0:
        resolved_instruments = [
            _normalize_choice(inst, SUPPORTED_INSTRUMENTS, "Piano", "instrument")
            for inst in instruments
        ]
        # Deduplicate while preserving order
        resolved_instruments = list(dict.fromkeys(resolved_instruments))
    else:
        resolved_instruments = list(genre_cfg["default_instruments"])

    limitations: list[str] = []
    if resolved_genre not in DATASET_LEARNED_GENRES:
        limitations.append(
            f"Genre '{resolved_genre}' is shaped via rule-based harmony, tempo, and instrumentation; "
            "the underlying neural model was trained on the Nottingham Folk MIDI dataset."
        )
    limitations.append(
        f"Mood '{resolved_mood}' and situation '{resolved_situation}' are mapped via "
        "transparent musical rules (key, density, dynamics) rather than learned mood labels."
    )

    return MusicalContextPlan(
        genre=resolved_genre,
        mood=resolved_mood,
        situation=resolved_situation,
        energy=resolved_energy,
        complexity=resolved_complexity,
        tempo_bpm=resolved_tempo,
        duration_seconds=resolved_duration,
        total_steps=total_steps,
        suggested_key=suggested_key,
        tonality=tonality,
        chord_characteristics=genre_cfg["chord_characteristics"],
        harmony_complexity=comp_cfg["harmony_complexity"],
        note_density=note_density,
        pitch_range=pitch_range,
        rhythmic_feel=genre_cfg["rhythmic_feel"],
        dynamics_velocity=velocity,
        recommended_temperature=comp_cfg["temperature"],
        instruments=resolved_instruments,
        limitations=limitations,
    )


def get_available_options() -> dict[str, Any]:
    """Return all supported context options and bounds for frontend/API discovery."""
    return {
        "genres": list(SUPPORTED_GENRES),
        "dataset_learned_genres": sorted(DATASET_LEARNED_GENRES),
        "moods": list(SUPPORTED_MOODS),
        "situations": list(SUPPORTED_SITUATIONS),
        "energy_levels": list(SUPPORTED_ENERGY_LEVELS),
        "complexity_levels": list(SUPPORTED_COMPLEXITY_LEVELS),
        "instruments": list(SUPPORTED_INSTRUMENTS),
        "tempo_bounds": {"min": MIN_TEMPO, "max": MAX_TEMPO, "default": DEFAULT_TEMPO},
        "duration_bounds": {
            "min": MIN_DURATION_SECONDS,
            "max": MAX_DURATION_SECONDS,
            "default": DEFAULT_DURATION_SECONDS,
            "presets": [15, 30, 60],
        },
    }
