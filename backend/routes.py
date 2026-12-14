"""Flask API and frontend route definitions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from flask import (
    Blueprint,
    current_app,
    jsonify,
    render_template,
    request,
    send_from_directory,
)
from werkzeug.utils import secure_filename

from composition.audio_exporter import render_midi_to_mp3
from composition.composition_manager import CompositionManager
from config import (
    DEFAULT_NUM_NOTES,
    DEFAULT_TEMPERATURE,
    DEFAULT_TEMPO,
    OUTPUTS_DIR,
)
from context.context_mapper import get_available_options
from generation.music_generator import validate_generation_params
from model.model_registry import get_active_model_id, list_registered_models
from reference.reference_processor import analyze_uploaded_reference

logger = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__)


def _get_composition_manager() -> CompositionManager | None:
    return current_app.config.get("COMPOSITION_MANAGER")


@api_bp.route("/", methods=["GET"])
def index() -> str:
    """Render the Context-Aware AI Music Composer workspace."""
    return render_template("index.html")


@api_bp.route("/api/health", methods=["GET"])
def health_check() -> tuple[Any, int]:
    """Return backend health, model availability, and configuration status."""
    generator = current_app.config.get("MUSIC_GENERATOR")
    comp_manager = _get_composition_manager()
    load_error = current_app.config.get("MODEL_LOAD_ERROR")

    model_loaded = generator is not None
    composer_ready = comp_manager is not None and comp_manager.generator is not None
    config_loaded = model_loaded and bool(getattr(generator, "model_config", None))

    payload: dict[str, Any] = {
        "status": "ok" if (model_loaded or composer_ready) else "degraded",
        "model_loaded": model_loaded,
        "composer_ready": composer_ready,
        "model_config_loaded": config_loaded,
        "active_model_id": (
            comp_manager.generator.model_id
            if composer_ready
            else get_active_model_id()
        ),
    }
    if config_loaded:
        payload["model_config"] = {
            "vocab_size": generator.model_config.get("vocab_size"),
            "sequence_length": generator.model_config.get("sequence_length"),
            "pitch_range": generator.model_config.get("pitch_range"),
        }
    if load_error:
        payload["message"] = "Baseline model is currently unavailable."

    return jsonify(payload), 200


@api_bp.route("/api/ready", methods=["GET"])
def readiness_check() -> tuple[Any, int]:
    """Readiness probe verifying required model artifacts are loaded."""
    comp_manager = _get_composition_manager()
    composer_ready = comp_manager is not None and comp_manager.generator is not None
    if not composer_ready:
        return (
            jsonify({"ready": False, "reason": "Primary music model is not loaded."}),
            503,
        )
    return (
        jsonify(
            {
                "ready": True,
                "active_model_id": comp_manager.generator.model_id,
            }
        ),
        200,
    )


@api_bp.route("/api/options", methods=["GET"])
def options_endpoint() -> tuple[Any, int]:
    """Return supported context options, bounds, and registered model metadata."""
    comp_manager = _get_composition_manager()
    active_id = (
        comp_manager.generator.model_id
        if comp_manager and comp_manager.generator
        else get_active_model_id()
    )
    payload = get_available_options()
    payload["models"] = list_registered_models()
    payload["active_model_id"] = active_id
    return jsonify(payload), 200


@api_bp.route("/api/reference/upload", methods=["POST"])
@api_bp.route("/api/reference/analyze", methods=["POST"])
def analyze_reference_endpoint() -> tuple[Any, int]:
    """Analyze an optional uploaded MIDI, MP3, or WAV reference file."""
    if "file" not in request.files:
        return (
            jsonify({"success": False, "error": "No file field found in request."}),
            400,
        )

    file_storage = request.files["file"]
    try:
        features = analyze_uploaded_reference(file_storage)
        return jsonify({"success": True, "features": features}), 200
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception:
        logger.exception("Reference analysis failed.")
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Failed to analyze the uploaded reference file. Ensure it is a valid MIDI, MP3, or WAV.",
                }
            ),
            400,
        )


@api_bp.route("/api/compositions", methods=["POST"])
def create_composition_endpoint() -> tuple[Any, int]:
    """Create a multi-track composition from user context and optional reference features."""
    comp_manager = _get_composition_manager()
    if comp_manager is None or comp_manager.generator is None:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Composer model is not loaded. Train a model before composing.",
                }
            ),
            503,
        )

    if not request.is_json:
        return jsonify({"success": False, "error": "Request body must be valid JSON."}), 400
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Malformed JSON payload."}), 400

    try:
        state = comp_manager.create_composition(
            genre=data.get("genre"),
            mood=data.get("mood"),
            situation=data.get("situation"),
            energy=data.get("energy"),
            tempo=data.get("tempo"),
            duration_seconds=data.get("duration_seconds"),
            instruments=data.get("instruments"),
            complexity=data.get("complexity"),
            preferred_key=data.get("preferred_key"),
            temperature=data.get("temperature"),
            random_seed=data.get("random_seed"),
            reference_features=data.get("reference_features"),
            reference_mode=data.get("reference_mode", "inspired"),
            similarity_options=data.get("similarity_options"),
        )
        return jsonify({"success": True, "composition": state.to_api_dict()}), 201
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception:
        logger.exception("Unexpected error creating composition.")
        return (
            jsonify({"success": False, "error": "Failed to generate composition."}),
            500,
        )


@api_bp.route("/api/compositions/<composition_id>", methods=["GET"])
def get_composition_endpoint(composition_id: str) -> tuple[Any, int]:
    """Retrieve an existing composition's state and metadata."""
    comp_manager = _get_composition_manager()
    if comp_manager is None:
        return jsonify({"success": False, "error": "Composer unavailable."}), 503
    try:
        state = comp_manager.get_composition(composition_id)
        return jsonify({"success": True, "composition": state.to_api_dict()}), 200
    except KeyError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404


@api_bp.route("/api/compositions/<composition_id>/regenerate-melody", methods=["POST"])
def regenerate_melody_endpoint(composition_id: str) -> tuple[Any, int]:
    """Regenerate only the melody track while preserving chords and bass."""
    comp_manager = _get_composition_manager()
    if comp_manager is None or comp_manager.generator is None:
        return jsonify({"success": False, "error": "Composer unavailable."}), 503

    data = request.get_json(silent=True) or {}
    try:
        state = comp_manager.regenerate_melody(
            composition_id=composition_id,
            temperature=data.get("temperature"),
            random_seed=data.get("random_seed"),
        )
        return jsonify({"success": True, "composition": state.to_api_dict()}), 200
    except KeyError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception:
        logger.exception("Error regenerating melody.")
        return jsonify({"success": False, "error": "Failed to regenerate melody."}), 500


@api_bp.route("/api/compositions/<composition_id>/regenerate-chords", methods=["POST"])
def regenerate_chords_endpoint(composition_id: str) -> tuple[Any, int]:
    """Regenerate chord progression and bass while preserving harmonically valid melody."""
    comp_manager = _get_composition_manager()
    if comp_manager is None:
        return jsonify({"success": False, "error": "Composer unavailable."}), 503

    data = request.get_json(silent=True) or {}
    try:
        state = comp_manager.regenerate_chords(
            composition_id=composition_id,
            random_seed=data.get("random_seed"),
            preserve_melody=bool(data.get("preserve_melody", True)),
        )
        return jsonify({"success": True, "composition": state.to_api_dict()}), 200
    except KeyError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except Exception:
        logger.exception("Error regenerating chords.")
        return jsonify({"success": False, "error": "Failed to regenerate chords."}), 500


@api_bp.route("/api/compositions/<composition_id>/regenerate-bass", methods=["POST"])
def regenerate_bass_endpoint(composition_id: str) -> tuple[Any, int]:
    """Regenerate only the bass track while preserving melody and chords."""
    comp_manager = _get_composition_manager()
    if comp_manager is None:
        return jsonify({"success": False, "error": "Composer unavailable."}), 503

    data = request.get_json(silent=True) or {}
    try:
        state = comp_manager.regenerate_bass(
            composition_id=composition_id,
            energy=data.get("energy"),
        )
        return jsonify({"success": True, "composition": state.to_api_dict()}), 200
    except KeyError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except Exception:
        logger.exception("Error regenerating bass.")
        return jsonify({"success": False, "error": "Failed to regenerate bass."}), 500


@api_bp.route("/api/compositions/<composition_id>/variation", methods=["POST"])
def variation_endpoint(composition_id: str) -> tuple[Any, int]:
    """Generate a fresh variation using the same context settings."""
    comp_manager = _get_composition_manager()
    if comp_manager is None or comp_manager.generator is None:
        return jsonify({"success": False, "error": "Composer unavailable."}), 503

    try:
        prev = comp_manager.get_composition(composition_id)
        plan = prev.context_plan
        state = comp_manager.create_composition(
            genre=plan.genre,
            mood=plan.mood,
            situation=plan.situation,
            energy=plan.energy,
            tempo=plan.tempo_bpm,
            duration_seconds=plan.duration_seconds,
            instruments=plan.instruments,
            complexity=plan.complexity,
            preferred_key=plan.suggested_key,
            temperature=prev.temperature,
            reference_features=prev.reference_features,
            similarity_options=prev.similarity_options,
        )
        return jsonify({"success": True, "composition": state.to_api_dict()}), 201
    except KeyError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except Exception:
        logger.exception("Error generating variation.")
        return jsonify({"success": False, "error": "Failed to create variation."}), 500


@api_bp.route("/api/compositions/<composition_id>", methods=["PATCH"])
def update_composition_endpoint(composition_id: str) -> tuple[Any, int]:
    """Update tempo, instruments, or energy on an existing composition."""
    comp_manager = _get_composition_manager()
    if comp_manager is None:
        return jsonify({"success": False, "error": "Composer unavailable."}), 503
    data = request.get_json(silent=True) or {}
    try:
        state = comp_manager.update_composition(
            composition_id=composition_id,
            tempo=data.get("tempo"),
            instruments=data.get("instruments"),
            energy=data.get("energy"),
        )
        return jsonify({"success": True, "composition": state.to_api_dict()}), 200
    except KeyError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@api_bp.route("/api/generate", methods=["POST"])
def generate_melody_endpoint() -> tuple[Any, int]:
    """Legacy Mode B endpoint: validate parameters, run baseline LSTM, return MIDI metadata."""
    generator = current_app.config.get("MUSIC_GENERATOR")
    if generator is None:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Model is not loaded. Train the model before generating melodies.",
                }
            ),
            503,
        )

    if not request.is_json:
        return (
            jsonify({"success": False, "error": "Request body must be valid JSON."}),
            400,
        )

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return (
            jsonify({"success": False, "error": "Malformed JSON payload."}),
            400,
        )

    try:
        raw_num_notes = data.get("num_notes", DEFAULT_NUM_NOTES)
        raw_temperature = data.get("temperature", DEFAULT_TEMPERATURE)
        raw_tempo = data.get("tempo", DEFAULT_TEMPO)
        raw_seed = data.get("random_seed", None)

        if isinstance(raw_num_notes, bool) or not isinstance(raw_num_notes, int):
            raise ValueError("num_notes must be an integer.")
        if isinstance(raw_temperature, bool) or not isinstance(
            raw_temperature, (int, float)
        ):
            raise ValueError("temperature must be a number.")
        if isinstance(raw_tempo, bool) or not isinstance(raw_tempo, int):
            raise ValueError("tempo must be an integer.")
        if raw_seed is not None and (
            isinstance(raw_seed, bool) or not isinstance(raw_seed, int)
        ):
            raise ValueError("random_seed must be an integer or null.")

        num_notes, temperature, tempo, random_seed = validate_generation_params(
            num_notes=raw_num_notes,
            temperature=float(raw_temperature),
            tempo=raw_tempo,
            random_seed=raw_seed,
        )
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

    outputs_dir: Path = Path(current_app.config.get("OUTPUTS_DIR", OUTPUTS_DIR))

    try:
        result = generator.generate_melody(
            num_notes=num_notes,
            temperature=temperature,
            tempo=tempo,
            random_seed=random_seed,
            output_dir=outputs_dir,
        )
    except ValueError as exc:
        logger.warning("Generation validation error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception:
        logger.exception("Unexpected error during melody generation.")
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Failed to generate melody due to an internal error.",
                }
            ),
            500,
        )

    midi_path = Path(result["midi_path"])
    mp3_path = render_midi_to_mp3(midi_path)
    filename = mp3_path.name
    return (
        jsonify(
            {
                "success": True,
                "message": "Melody generated successfully",
                "filename": filename,
                "midi_filename": result["filename"],
                "download_url": f"/api/download/{filename}",
                "tempo": result["tempo"],
                "temperature": result["temperature"],
                "num_notes": result["num_notes"],
                "note_events": result["note_events"],
            }
        ),
        200,
    )


@api_bp.route("/api/download/<path:filename>", methods=["GET"])
def download_midi_endpoint(filename: str) -> Any:
    """Safely serve a generated MIDI file from the designated outputs directory."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return jsonify({"success": False, "error": "Invalid filename."}), 400

    safe_name = secure_filename(filename)
    if safe_name != filename or not safe_name.lower().endswith((".mp3", ".mid", ".midi")):
        return jsonify({"success": False, "error": "Invalid audio filename."}), 400

    outputs_dir: Path = Path(current_app.config.get("OUTPUTS_DIR", OUTPUTS_DIR)).resolve()
    target_path = (outputs_dir / safe_name).resolve()

    if target_path.parent != outputs_dir:
        return jsonify({"success": False, "error": "Invalid file path."}), 400

    if not target_path.exists() or not target_path.is_file():
        return jsonify({"success": False, "error": "Requested file not found."}), 404

    mime = "audio/mpeg" if safe_name.lower().endswith(".mp3") else "audio/midi"
    return send_from_directory(
        directory=str(outputs_dir),
        path=safe_name,
        as_attachment=True,
        mimetype=mime,
    )
