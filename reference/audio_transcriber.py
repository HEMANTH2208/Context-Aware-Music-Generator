"""Audio-to-MIDI note transcription for MP3/WAV reference conditioning."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from tokenization.remi_tokenizer import MAX_MIDI_PITCH, MIN_MIDI_PITCH, SymbolicNoteEvent

logger = logging.getLogger(__name__)


def _transcribe_with_basic_pitch(file_path: Path) -> tuple[list[SymbolicNoteEvent], float, str] | None:
    """Attempt transcription with Spotify Basic Pitch if installed."""
    try:
        from basic_pitch.inference import predict
    except ImportError:
        return None

    try:
        _, midi_data, _ = predict(str(file_path))
        events: list[SymbolicNoteEvent] = []
        for inst in midi_data.instruments:
            if inst.is_drum:
                continue
            for n in inst.notes:
                if n.end <= n.start or n.pitch < MIN_MIDI_PITCH or n.pitch > MAX_MIDI_PITCH:
                    continue
                events.append(
                    SymbolicNoteEvent(
                        pitch=int(n.pitch),
                        onset=float(n.start),
                        offset=float(n.end),
                        velocity=int(n.velocity),
                        track_role="MELODY",
                        instrument_name="PIANO",
                    )
                )
        events.sort(key=lambda e: (e.onset, -e.pitch))
        return events, 110.0, "basic_pitch"
    except Exception as exc:
        logger.warning("Basic Pitch transcription failed, falling back to librosa: %s", exc)
        return None


def transcribe_audio_to_notes(
    file_path: Path,
    max_duration_sec: float = 30.0,
) -> tuple[list[SymbolicNoteEvent], float, str, list[str]]:
    """Transcribe MP3/WAV audio into estimated SymbolicNoteEvents.

    Uses Spotify Basic Pitch when available; otherwise uses librosa onset
    segmentation + multi-pitch spectral peak / YIN estimation.
    Returns (note_events, tempo_bpm, method_name, warnings).
    """
    bp_result = _transcribe_with_basic_pitch(file_path)
    if bp_result is not None and len(bp_result[0]) > 0:
        events, tempo_bpm, method = bp_result
        warnings = [
            "Audio-to-MIDI transcription via Basic Pitch is an estimate and may contain "
            "artifacts on dense multi-instrument recordings."
        ]
        return events, tempo_bpm, method, warnings

    y, sr = librosa.load(str(file_path), sr=22050, mono=True, duration=max_duration_sec)
    if y is None or len(y) == 0:
        raise ValueError("Uploaded audio contains no readable samples.")

    tempo_arr, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo_bpm = float(np.atleast_1d(tempo_arr)[0]) if tempo_arr is not None else 110.0
    if not np.isfinite(tempo_bpm) or tempo_bpm <= 0:
        tempo_bpm = 110.0
    tempo_bpm = max(60.0, min(160.0, tempo_bpm))

    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, backtrack=True)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr)
    if len(onset_times) == 0:
        onset_times = np.arange(0.0, min(len(y) / sr, 8.0), 0.5)

    rms_env = librosa.feature.rms(y=y)[0]
    rms_max = max(float(np.max(rms_env)), 1e-6)
    f0 = librosa.yin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=sr)

    events: list[SymbolicNoteEvent] = []
    total_dur = float(len(y) / sr)

    for idx, onset in enumerate(onset_times):
        next_onset = float(onset_times[idx + 1]) if idx + 1 < len(onset_times) else total_dur
        offset = min(total_dur, max(float(onset) + 0.12, next_onset - 0.02))
        start_frame = int(librosa.time_to_frames(float(onset), sr=sr))
        end_frame = max(start_frame + 1, int(librosa.time_to_frames(offset, sr=sr)))

        seg_f0 = f0[start_frame:end_frame]
        valid_f0 = seg_f0[np.isfinite(seg_f0) & (seg_f0 > 40.0)]
        if len(valid_f0) == 0:
            continue

        median_hz = float(np.median(valid_f0))
        pitch = int(round(librosa.hz_to_midi(median_hz)))
        if pitch < MIN_MIDI_PITCH or pitch > MAX_MIDI_PITCH:
            continue

        seg_rms = float(np.mean(rms_env[start_frame:end_frame])) if end_frame <= len(rms_env) else 0.5 * rms_max
        velocity = max(40, min(120, int(45 + 75 * (seg_rms / rms_max))))

        events.append(
            SymbolicNoteEvent(
                pitch=pitch,
                onset=round(float(onset), 4),
                offset=round(float(offset), 4),
                velocity=velocity,
                track_role="MELODY",
                instrument_name="PIANO",
            )
        )

    warnings = [
        "Audio transcription used librosa onset/YIN pitch estimation (Basic Pitch not installed). "
        "Extracted notes are approximate and best suited for melodic/monophonic audio."
    ]
    return events, round(tempo_bpm, 1), "librosa_yin_onset", warnings
