"""Audio reference file analyzer (MP3/WAV) using librosa."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np

PITCH_CLASS_NAMES: tuple[str, ...] = (
    "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"
)

# Simple major/minor chroma templates for approximate key profile estimation
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _estimate_key_from_chroma(chroma_mean: np.ndarray) -> str:
    """Estimate approximate key from mean 12-bin chroma energy."""
    if np.sum(chroma_mean) <= 0:
        return "C major"
    best_score = -1.0
    best_key = "C major"
    for shift in range(12):
        maj_corr = float(np.corrcoef(chroma_mean, np.roll(MAJOR_PROFILE, shift))[0, 1])
        min_corr = float(np.corrcoef(chroma_mean, np.roll(MINOR_PROFILE, shift))[0, 1])
        if np.isfinite(maj_corr) and maj_corr > best_score:
            best_score = maj_corr
            best_key = f"{PITCH_CLASS_NAMES[shift]} major"
        if np.isfinite(min_corr) and min_corr > best_score:
            best_score = min_corr
            best_key = f"{PITCH_CLASS_NAMES[shift]} minor"
    return best_key


def analyze_audio_reference(file_path: Path) -> dict[str, Any]:
    """Extract approximate tempo, harmonic profile, RMS energy, and onset density from MP3/WAV."""
    y, sr = librosa.load(str(file_path), sr=22050, mono=True, duration=60.0)
    if y is None or len(y) == 0:
        raise ValueError("Uploaded audio file contains no readable audio samples.")

    tempo_arr, _ = librosa.beat.beat_track(y=y, sr=sr)
    raw_tempo = float(np.atleast_1d(tempo_arr)[0]) if tempo_arr is not None else 110.0
    if not np.isfinite(raw_tempo) or raw_tempo <= 0:
        raw_tempo = 110.0

    rms = float(np.mean(librosa.feature.rms(y=y)))
    onsets = librosa.onset.onset_detect(y=y, sr=sr)
    duration_sec = max(float(len(y) / sr), 1.0)
    onset_density = len(onsets) / duration_sec

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    estimated_key = _estimate_key_from_chroma(chroma_mean)

    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))

    if rms < 0.04 and onset_density < 2.0:
        energy_level = "Low"
    elif rms > 0.12 or onset_density > 4.5:
        energy_level = "High"
    else:
        energy_level = "Medium"

    normalized_density = max(0.40, min(0.95, round(onset_density / 6.0, 2)))

    return {
        "source_type": "audio",
        "filename": file_path.name,
        "tempo_bpm": int(round(max(60.0, min(160.0, raw_tempo)))),
        "raw_tempo_bpm": round(raw_tempo, 1),
        "estimated_key": estimated_key,
        "rms_energy": round(rms, 4),
        "onset_density": round(onset_density, 2),
        "note_density": normalized_density,
        "energy_level": energy_level,
        "spectral_centroid_hz": round(centroid, 1),
        "duration_seconds": round(duration_sec, 2),
        "disclaimer": (
            "Audio analysis extracts approximate tempo, energy, and harmonic profile; "
            "it does not transcribe individual notes or instruments."
        ),
    }
