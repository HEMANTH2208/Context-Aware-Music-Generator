"""Synthesizes multi-track PrettyMIDI objects into MP3 audio files via lameenc."""

from __future__ import annotations

import logging
from pathlib import Path

import lameenc
import numpy as np
import pretty_midi

logger = logging.getLogger(__name__)

SAMPLE_RATE: int = 44100


def _adsr_envelope(
    num_samples: int,
    sr: int,
    attack_sec: float,
    decay_sec: float,
    sustain_level: float,
    release_sec: float,
) -> np.ndarray:
    """Build a smooth ADSR amplitude envelope for a single note."""
    if num_samples <= 0:
        return np.empty((0,), dtype=np.float32)

    a_len = min(num_samples, max(1, int(attack_sec * sr)))
    d_len = min(max(0, num_samples - a_len), int(decay_sec * sr))
    r_len = min(max(0, num_samples - a_len - d_len), int(release_sec * sr))
    s_len = max(0, num_samples - a_len - d_len - r_len)

    parts = [np.linspace(0.0, 1.0, a_len, dtype=np.float32)]
    if d_len > 0:
        parts.append(np.linspace(1.0, sustain_level, d_len, dtype=np.float32))
    if s_len > 0:
        parts.append(np.full(s_len, sustain_level, dtype=np.float32))
    if r_len > 0:
        end_start = sustain_level if (s_len > 0 or d_len > 0) else 1.0
        parts.append(np.linspace(end_start, 0.0, r_len, dtype=np.float32))

    return np.concatenate(parts)[:num_samples]


def _instrument_voice(program: int) -> tuple[list[tuple[int, float]], tuple[float, float, float, float]]:
    """Return (harmonics [(mult, amp)...], (attack, decay, sustain, release)) for GM program."""
    if 24 <= program <= 31:  # Guitar
        return [(1, 1.0), (2, 0.55), (3, 0.25), (4, 0.1)], (0.008, 0.18, 0.25, 0.15)
    if 32 <= program <= 39:  # Bass
        return [(1, 1.0), (2, 0.45), (3, 0.12)], (0.015, 0.12, 0.65, 0.12)
    if 40 <= program <= 55:  # Strings
        return [(1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)], (0.14, 0.2, 0.72, 0.28)
    if 80 <= program <= 103:  # Synthesizer
        return [(1, 1.0), (3, 0.45), (5, 0.22)], (0.015, 0.12, 0.6, 0.18)
    # Piano / default
    return [(1, 1.0), (2, 0.42), (3, 0.18), (4, 0.08)], (0.01, 0.22, 0.38, 0.22)


def _synthesize_drum_hit(pitch: int, num_samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize basic kick (36), snare (38), or hi-hat (42+) percussion."""
    t = np.arange(num_samples, dtype=np.float32) / float(sr)
    if pitch in (35, 36):  # Kick
        freq = 110.0 * np.exp(-18.0 * t) + 42.0
        phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
        return np.sin(phase) * np.exp(-10.0 * t) * 0.85
    if pitch in (38, 40):  # Snare
        noise = rng.uniform(-1.0, 1.0, num_samples).astype(np.float32)
        body = np.sin(2.0 * np.pi * 185.0 * t) * np.exp(-20.0 * t)
        return (noise * np.exp(-14.0 * t) * 0.45 + body * 0.4)
    # Hi-hat / other percussion
    noise = rng.uniform(-1.0, 1.0, num_samples).astype(np.float32)
    return noise * np.exp(-32.0 * t) * 0.25


def render_midi_to_mp3(
    midi_path: Path,
    mp3_path: Path | None = None,
    sr: int = SAMPLE_RATE,
    bitrate: int = 192,
) -> Path:
    """Render a PrettyMIDI file into a standard MP3 audio file."""
    if not midi_path.exists():
        raise FileNotFoundError(f"MIDI file not found for MP3 rendering: {midi_path}")

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    end_time = max(float(midi.get_end_time()) + 0.5, 1.0)
    total_samples = int(end_time * sr)
    mix = np.zeros(total_samples, dtype=np.float32)
    rng = np.random.default_rng(0)

    for inst in midi.instruments:
        harmonics, adsr = _instrument_voice(inst.program)
        for note in inst.notes:
            start_idx = max(0, int(note.start * sr))
            end_idx = min(total_samples, max(start_idx + 1, int((note.end + 0.08) * sr)))
            n_len = end_idx - start_idx
            if n_len <= 0:
                continue

            amp = (float(note.velocity) / 127.0) * 0.35
            if inst.is_drum:
                hit = _synthesize_drum_hit(note.pitch, min(n_len, int(0.35 * sr)), sr, rng)
                mix[start_idx : start_idx + len(hit)] += hit * amp
                continue

            freq = 440.0 * (2.0 ** ((float(note.pitch) - 69.0) / 12.0))
            t = np.arange(n_len, dtype=np.float32) / float(sr)
            wave = np.zeros(n_len, dtype=np.float32)
            for mult, h_amp in harmonics:
                if freq * mult < sr * 0.45:
                    wave += h_amp * np.sin(2.0 * np.pi * freq * mult * t)
            wave /= sum(h_amp for _, h_amp in harmonics)
            env = _adsr_envelope(n_len, sr, *adsr)
            mix[start_idx:end_idx] += wave * env * amp

    peak = float(np.max(np.abs(mix)))
    if peak > 1e-6:
        mix = (mix / peak) * 0.88

    pcm16 = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)

    encoder = lameenc.Encoder()
    encoder.set_bit_rate(bitrate)
    encoder.set_in_sample_rate(sr)
    encoder.set_channels(1)
    encoder.set_quality(2)

    mp3_bytes = encoder.encode(pcm16.tobytes()) + encoder.flush()
    out_path = mp3_path if mp3_path is not None else midi_path.with_suffix(".mp3")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(mp3_bytes)
    logger.info("Rendered MP3 (%d bytes) -> %s", len(mp3_bytes), out_path)
    return out_path
