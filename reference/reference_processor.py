"""Safe upload handling, dispatch, and context conditioning for reference music."""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from config import ALLOWED_REFERENCE_EXTENSIONS, MAX_REFERENCE_FILE_BYTES
from context.context_mapper import MusicalContextPlan
from reference.audio_analyzer import analyze_audio_reference
from reference.midi_analyzer import analyze_midi_reference

logger = logging.getLogger(__name__)


def analyze_uploaded_reference(file_storage: FileStorage) -> dict[str, Any]:
    """Validate, temporarily store, analyze, and clean up an uploaded reference file."""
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
        return analyze_audio_reference(tmp_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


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

    tempo_bpm = int(reference_features["tempo_bpm"]) if use_tempo and "tempo_bpm" in reference_features else plan.tempo_bpm
    suggested_key = str(reference_features["estimated_key"]) if use_harmony and "estimated_key" in reference_features else plan.suggested_key
    tonality = "minor" if "minor" in suggested_key.lower() else "major"
    energy = str(reference_features["energy_level"]) if use_energy and "energy_level" in reference_features else plan.energy
    note_density = float(reference_features["note_density"]) if use_rhythm and "note_density" in reference_features else plan.note_density

    from config import BEATS_PER_STEP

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
