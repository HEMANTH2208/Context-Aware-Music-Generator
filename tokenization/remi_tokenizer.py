"""REMI-style symbolic music tokenizer supporting polyphony, chords, tracks, and reference conditioning."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pretty_midi

logger = logging.getLogger(__name__)

TOKENIZER_VERSION: str = "remi_v1"

MIN_MIDI_PITCH: int = 21
MAX_MIDI_PITCH: int = 108
STEPS_PER_BAR: int = 16  # 16th-note grid in 4/4 time
MAX_DURATION_STEPS: int = 16
VELOCITY_BINS: tuple[int, ...] = (32, 48, 64, 80, 96, 108, 118, 127)
TEMPO_BINS: tuple[int, ...] = (60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160)

PITCH_CLASSES: tuple[str, ...] = (
    "C", "CSHARP", "D", "EFLAT", "E", "F", "FSHARP", "G", "AFLAT", "A", "BFLAT", "B"
)
CHORD_QUALITIES: tuple[str, ...] = ("MAJOR", "MINOR", "DIM")

SPECIAL_TOKENS: tuple[str, ...] = (
    "PAD",
    "BOS",
    "EOS",
    "REFERENCE_START",
    "REFERENCE_END",
    "GENERATE_NEW_COMPOSITION",
)

GENERATION_MODE_TOKENS: tuple[str, ...] = (
    "GENERATION_MODE_NORMAL",
    "GENERATION_MODE_INSPIRED",
    "GENERATION_MODE_CONTINUATION",
    "GENERATION_MODE_VARIATION",
)

GENRE_TOKENS: tuple[str, ...] = (
    "GENRE_FOLK",
    "GENRE_CLASSICAL",
    "GENRE_JAZZ",
    "GENRE_POP",
    "GENRE_CINEMATIC",
    "GENRE_AMBIENT",
    "GENRE_ELECTRONIC",
)

MOOD_TOKENS: tuple[str, ...] = (
    "MOOD_HAPPY",
    "MOOD_SAD",
    "MOOD_CALM",
    "MOOD_ROMANTIC",
    "MOOD_MYSTERIOUS",
    "MOOD_TENSE",
    "MOOD_EMOTIONAL",
    "MOOD_ENERGETIC",
)

ENERGY_TOKENS: tuple[str, ...] = (
    "ENERGY_LOW",
    "ENERGY_MEDIUM",
    "ENERGY_HIGH",
)

INSTRUMENT_TOKENS: tuple[str, ...] = (
    "INSTRUMENT_PIANO",
    "INSTRUMENT_GUITAR",
    "INSTRUMENT_STRINGS",
    "INSTRUMENT_SYNTHESIZER",
    "INSTRUMENT_BASS",
    "INSTRUMENT_PERCUSSION",
)

TRACK_TOKENS: tuple[str, ...] = (
    "TRACK_MELODY",
    "TRACK_CHORDS",
    "TRACK_BASS",
    "TRACK_PERCUSSION",
)


@dataclass(frozen=True)
class SymbolicNoteEvent:
    """Normalized note event used by REMI tokenization and reference conditioning."""

    pitch: int
    onset: float
    offset: float
    velocity: int
    track_role: str = "MELODY"
    instrument_name: str = "PIANO"


def _build_vocabulary() -> dict[str, int]:
    """Construct the deterministic REMI + conditioning vocabulary."""
    tokens: list[str] = []
    tokens.extend(SPECIAL_TOKENS)
    tokens.extend(GENERATION_MODE_TOKENS)
    tokens.extend(GENRE_TOKENS)
    tokens.extend(MOOD_TOKENS)
    tokens.extend(ENERGY_TOKENS)
    tokens.extend(INSTRUMENT_TOKENS)
    tokens.extend(TRACK_TOKENS)
    tokens.append("BAR_START")
    tokens.extend(f"POSITION_{i}" for i in range(STEPS_PER_BAR))
    tokens.extend(f"PITCH_{p}" for p in range(MIN_MIDI_PITCH, MAX_MIDI_PITCH + 1))
    tokens.extend(f"DURATION_{d}" for d in range(1, MAX_DURATION_STEPS + 1))
    tokens.extend(f"VELOCITY_{i}" for i in range(1, len(VELOCITY_BINS) + 1))
    tokens.extend(f"TEMPO_{t}" for t in TEMPO_BINS)
    tokens.append("CHORD_NONE")
    for pc in PITCH_CLASSES:
        for qual in CHORD_QUALITIES:
            tokens.append(f"CHORD_{pc}_{qual}")

    return {tok: idx for idx, tok in enumerate(tokens)}


def _quantize_velocity(velocity: int) -> int:
    """Map MIDI velocity (1..127) to 1-based bin index (1..8)."""
    v = max(1, min(127, int(velocity)))
    best_idx = 1
    best_diff = 999
    for idx, center in enumerate(VELOCITY_BINS, start=1):
        diff = abs(v - center)
        if diff < best_diff:
            best_diff = diff
            best_idx = idx
    return best_idx


def _quantize_tempo(tempo_bpm: float) -> int:
    """Map BPM to nearest TEMPO_* bin."""
    t = max(60.0, min(160.0, float(tempo_bpm)))
    return min(TEMPO_BINS, key=lambda b: abs(b - t))


def _program_to_instrument_token(program: int, is_drum: bool) -> str:
    if is_drum:
        return "INSTRUMENT_PERCUSSION"
    if 24 <= program <= 31:
        return "INSTRUMENT_GUITAR"
    if 32 <= program <= 39:
        return "INSTRUMENT_BASS"
    if 40 <= program <= 55:
        return "INSTRUMENT_STRINGS"
    if 80 <= program <= 103:
        return "INSTRUMENT_SYNTHESIZER"
    return "INSTRUMENT_PIANO"


class REMITokenizer:
    """Versioned REMI tokenizer for polyphonic multi-track MIDI and reference conditioning."""

    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        self.version = TOKENIZER_VERSION
        self.token_to_id: dict[str, int] = vocab if vocab is not None else _build_vocabulary()
        self.id_to_token: dict[int, str] = {v: k for k, v in self.token_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id["PAD"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["BOS"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["EOS"]

    def save(self, path: Path) -> Path:
        """Persist tokenizer version and vocabulary to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "vocab_size": self.vocab_size,
            "steps_per_bar": STEPS_PER_BAR,
            "velocity_bins": list(VELOCITY_BINS),
            "tempo_bins": list(TEMPO_BINS),
            "token_to_id": self.token_to_id,
        }
        with path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return path

    @classmethod
    def load(cls, path: Path) -> "REMITokenizer":
        """Load a versioned REMITokenizer from JSON."""
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        tok = cls(vocab=payload["token_to_id"])
        tok.version = str(payload.get("version", TOKENIZER_VERSION))
        return tok

    def encode_tokens(self, token_names: list[str]) -> list[int]:
        """Convert symbolic token names to integer IDs."""
        return [
            self.token_to_id[name]
            for name in token_names
            if name in self.token_to_id
        ]

    def decode_ids(self, token_ids: list[int]) -> list[str]:
        """Convert integer token IDs back to symbolic token names."""
        return [self.id_to_token.get(int(tid), "PAD") for tid in token_ids]

    def extract_note_events_from_midi(
        self, midi_path: Path, max_notes: int | None = None
    ) -> tuple[list[SymbolicNoteEvent], float]:
        """Parse a MIDI file into normalized polyphonic SymbolicNoteEvents and tempo."""
        midi = pretty_midi.PrettyMIDI(str(midi_path))
        tempo_bpm = 110.0
        try:
            _, tempi = midi.get_tempo_changes()
            if len(tempi) > 0 and tempi[0] > 0:
                tempo_bpm = float(tempi[0])
        except Exception:
            pass

        events: list[SymbolicNoteEvent] = []
        for inst in midi.instruments:
            if inst.is_drum:
                continue
            inst_tok = _program_to_instrument_token(inst.program, inst.is_drum)
            inst_name = inst_tok.replace("INSTRUMENT_", "")
            track_role = "BASS" if inst_name == "BASS" else "MELODY"
            for n in inst.notes:
                if n.end <= n.start:
                    continue
                if n.pitch < MIN_MIDI_PITCH or n.pitch > MAX_MIDI_PITCH:
                    continue
                events.append(
                    SymbolicNoteEvent(
                        pitch=int(n.pitch),
                        onset=float(n.start),
                        offset=float(n.end),
                        velocity=int(n.velocity),
                        track_role=track_role,
                        instrument_name=inst_name,
                    )
                )

        events.sort(key=lambda e: (e.onset, -e.pitch))
        if max_notes is not None:
            events = events[:max_notes]
        return events, tempo_bpm

    def notes_to_remi_tokens(
        self,
        events: list[SymbolicNoteEvent],
        tempo_bpm: float = 110.0,
        chord_by_bar: dict[int, str] | None = None,
        max_bars: int | None = None,
    ) -> list[str]:
        """Convert SymbolicNoteEvents into REMI token names preserving polyphony."""
        if not events:
            return []

        tempo_bin = _quantize_tempo(tempo_bpm)
        step_sec = (60.0 / float(tempo_bpm)) / 4.0  # 16th-note step duration

        quantized: list[tuple[int, int, SymbolicNoteEvent, int]] = []
        for ev in events:
            start_step = max(0, int(round(ev.onset / step_sec)))
            dur_steps = max(1, min(MAX_DURATION_STEPS, int(round((ev.offset - ev.onset) / step_sec))))
            bar_idx = start_step // STEPS_PER_BAR
            if max_bars is not None and bar_idx >= max_bars:
                continue
            pos_idx = start_step % STEPS_PER_BAR
            quantized.append((bar_idx, pos_idx, ev, dur_steps))

        quantized.sort(key=lambda x: (x[0], x[1], -x[2].pitch))
        if not quantized:
            return []

        tokens: list[str] = []
        current_bar = -1
        current_pos = -1

        for bar_idx, pos_idx, ev, dur_steps in quantized:
            while current_bar < bar_idx:
                current_bar += 1
                current_pos = -1
                tokens.append("BAR_START")
                if current_bar == 0:
                    tokens.append(f"TEMPO_{tempo_bin}")
                if chord_by_bar and current_bar in chord_by_bar:
                    chord_tok = chord_by_bar[current_bar]
                    if chord_tok in self.token_to_id:
                        tokens.append(chord_tok)

            if pos_idx != current_pos:
                current_pos = pos_idx
                tokens.append(f"POSITION_{pos_idx}")

            vel_bin = _quantize_velocity(ev.velocity)
            tokens.append(f"PITCH_{ev.pitch}")
            tokens.append(f"DURATION_{dur_steps}")
            tokens.append(f"VELOCITY_{vel_bin}")

        return tokens

    def remi_tokens_to_notes(
        self,
        token_names: list[str],
        default_tempo_bpm: float = 110.0,
    ) -> tuple[list[SymbolicNoteEvent], float]:
        """Decode REMI token names back into SymbolicNoteEvents and tempo."""
        tempo_bpm = float(default_tempo_bpm)
        for tok in token_names:
            if tok.startswith("TEMPO_"):
                try:
                    tempo_bpm = float(tok.split("_", 1)[1])
                    break
                except ValueError:
                    pass

        step_sec = (60.0 / max(tempo_bpm, 40.0)) / 4.0
        bar_idx = -1
        pos_idx = 0
        pending_pitch: int | None = None
        pending_dur: int = 2
        pending_vel: int = 80
        track_role = "MELODY"
        inst_name = "PIANO"
        events: list[SymbolicNoteEvent] = []

        def _flush_pending() -> None:
            nonlocal pending_pitch, pending_dur, pending_vel
            if pending_pitch is None or bar_idx < 0:
                pending_pitch = None
                return
            step = bar_idx * STEPS_PER_BAR + pos_idx
            onset = round(step * step_sec, 4)
            offset = round((step + pending_dur) * step_sec, 4)
            events.append(
                SymbolicNoteEvent(
                    pitch=pending_pitch,
                    onset=onset,
                    offset=max(onset + 0.05, offset),
                    velocity=pending_vel,
                    track_role=track_role,
                    instrument_name=inst_name,
                )
            )
            pending_pitch = None
            pending_dur = 2
            pending_vel = 80

        for tok in token_names:
            if tok == "BAR_START":
                _flush_pending()
                bar_idx += 1
                pos_idx = 0
            elif tok.startswith("POSITION_"):
                _flush_pending()
                pos_idx = int(tok.split("_", 1)[1])
            elif tok.startswith("TRACK_"):
                _flush_pending()
                track_role = tok.replace("TRACK_", "")
            elif tok.startswith("INSTRUMENT_"):
                _flush_pending()
                inst_name = tok.replace("INSTRUMENT_", "")
            elif tok.startswith("PITCH_"):
                _flush_pending()
                pending_pitch = int(tok.split("_", 1)[1])
            elif tok.startswith("DURATION_") and pending_pitch is not None:
                pending_dur = int(tok.split("_", 1)[1])
            elif tok.startswith("VELOCITY_") and pending_pitch is not None:
                v_idx = int(tok.split("_", 1)[1]) - 1
                pending_vel = VELOCITY_BINS[max(0, min(len(VELOCITY_BINS) - 1, v_idx))]
                _flush_pending()
            elif tok == "EOS":
                _flush_pending()
                break

        _flush_pending()
        return events, tempo_bpm
