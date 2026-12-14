"""Safe upload handling, MIDI/audio note extraction, and reference conditioning."""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from config import ALLOWED_REFERENCE_EXTENSIONS, BEATS_PER_STEP, MAX_REFERENCE_FILE_BYTES
from context.context_mapper import MusicalContextPlan
from reference.audio_analyzer import analyze_audio_reference
from reference.audio_transcriber import transcribe_audio_to_notes
from reference.midi_analyzer import analyze_midi_reference
from tokenization.remi_tokenizer import REMITokenizer

logger = logging.getLogger(__name__)

VALID_REFERENCE_MODES: tuple[str, ...] = ("inspired", "continuation", "variation")


def _analyze_audio_with_notes(file_path: Path) -> dict[str, Any]:
    """Run both librosa audio feature extraction and audio-to-MIDI note transcription."""
    audio_meta = analyze_audio_reference(file_path)
    note_events, tempo_bpm, method, warnings = transcribe_audio_to_notes(file_path)

    tokenizer = REMITokenizer()
    remi_tokens = tokenizer.notes_to_remi_tokens(
        note_events, tempo_bpm=tempo_bpm, max_bars=4
    )[:96]
    pitches = [ev.pitch for ev in note_events]

    audio_meta.update(
        {
            "transcription_method": method,
            "note_count": len(note_events),
            "pitch_range": [int(min(pitches)), int(max(pitches))] if pitches else [60, 72],
            "extracted_pitches": pitches[:96],
            "remi_tokens": remi_tokens,
            "warnings": warnings,
        }
    )
    return audio_meta


def analyze_uploaded_reference(file_storage: FileStorage) -> dict[str, Any]:
    """Validate, temporarily store, extract note events + REMI tokens, and clean up."""
    if file_storage is None or not file_storage.filename:
        raise ValueError("No reference file was provided.")

    safe_name = secure_filename(file_storage.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_REFERENCE_EXTENSIONS:
        raise ValueError(
            f"Unsupported reference format '{ext}'. Allowed: {', '.join(ALLOWED_REFERENCE_EXTENSIONS)}"
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="ref_upload_"))
    tmp_path = tmp_dir / safe_name

    try:
        file_storage.save(str(tmp_path))
        size_bytes = tmp_path.stat().st_size
        if size_bytes == 0:
            raise ValueError("Uploaded reference file is empty.")
        if size_bytes > MAX_REFERENCE_FILE_BYTES:
            raise ValueError(
                f"Reference file exceeds maximum allowed size ({MAX_REFERENCE_FILE_BYTES // (1024 * 1024)} MB)."
            )

        if ext in (".mid", ".midi"):
            return analyze_midi_reference(tmp_path)
        return _analyze_audio_with_notes(tmp_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def select_reference_tokens_for_mode(
    reference_features: dict[str, Any] | None,
    reference_mode: str = "inspired",
) -> list[str]:
    """Select REMI conditioning tokens according to the chosen reference mode."""
    if not reference_features:
        return []
    tokens = list(reference_features.get("remi_tokens", []))
    if not tokens:
        return []
    mode = reference_mode.lower()
    if mode == "variation":
        # Short motif slice from the reference for structural variation
        return tokens[:36]
    if mode == "continuation":
        # Leading segment for musical continuation
        return tokens[:72]
    return tokens[:96]


def apply_reference_to_plan(
    plan: MusicalContextPlan,
    reference_features: dict[str, Any] | None,
    similarity_options: dict[str, bool] | None = None,
) -> MusicalContextPlan:
    """Blend extracted reference features into a MusicalContextPlan without copying melody."""
    if not reference_features:
        return plan

    opts = similarity_options or {}
    use_tempo = opts.get("similar_tempo", True)
    use_harmony = opts.get("similar_harmony", True)
    use_rhythm = opts.get("similar_rhythm", True)
    use_energy = opts.get("similar_energy", True)

    tempo_bpm = (
        int(reference_features["tempo_bpm"])
        if use_tempo and "tempo_bpm" in reference_features
        else plan.tempo_bpm
    )
    suggested_key = (
        str(reference_features["estimated_key"])
        if use_harmony and "estimated_key" in reference_features
        else plan.suggested_key
    )
    tonality = "minor" if "minor" in suggested_key.lower() else "major"
    energy = (
        str(reference_features["energy_level"])
        if use_energy and "energy_level" in reference_features
        else plan.energy
    )
    note_density = (
        float(reference_features["note_density"])
        if use_rhythm and "note_density" in reference_features
        else plan.note_density
    )

    step_seconds = (60.0 / float(tempo_bpm)) * BEATS_PER_STEP
    total_steps = max(16, int(round(plan.duration_seconds / step_seconds)))

    return replace(
        plan,
        tempo_bpm=tempo_bpm,
        total_steps=total_steps,
        suggested_key=suggested_key,
        tonality=tonality,
        energy=energy,
        note_density=note_density,
    )
