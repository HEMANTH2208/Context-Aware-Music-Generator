"""Flask API and frontend route definitions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from flask import Blueprint, current_app, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from config import (
    DEFAULT_NUM_NOTES,
    DEFAULT_TEMPERATURE,
    DEFAULT_TEMPO,
    OUTPUTS_DIR,
)
from generation.music_generator import validate_generation_params

logger = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__)


@api_bp.route("/", methods=["GET"])
def index() -> str:
    """Render the main AI Melody Generator web interface."""
    return render_template("index.html")


@api_bp.route("/api/health", methods=["GET"])
def health_check() -> tuple[Any, int]:
    """Return backend health, model availability, and configuration status."""
    generator = current_app.config.get("MUSIC_GENERATOR")
    load_error = current_app.config.get("MODEL_LOAD_ERROR")

    model_loaded = generator is not None
    config_loaded = model_loaded and bool(getattr(generator, "model_config", None))

    payload: dict[str, Any] = {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_config_loaded": config_loaded,
    }
    if config_loaded:
        payload["model_config"] = {
            "vocab_size": generator.model_config.get("vocab_size"),
            "sequence_length": generator.model_config.get("sequence_length"),
            "pitch_range": generator.model_config.get("pitch_range"),
        }
    if load_error:
        payload["message"] = "Trained model is currently unavailable."

    return jsonify(payload), 200


@api_bp.route("/api/generate", methods=["POST"])
def generate_melody_endpoint() -> tuple[Any, int]:
    """Validate generation parameters, run LSTM inference, and return MIDI metadata."""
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

    filename = result["filename"]
    return (
        jsonify(
            {
                "success": True,
                "message": "Melody generated successfully",
                "filename": filename,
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
    if safe_name != filename or not safe_name.lower().endswith((".mid", ".midi")):
        return jsonify({"success": False, "error": "Invalid MIDI filename."}), 400

    outputs_dir: Path = Path(current_app.config.get("OUTPUTS_DIR", OUTPUTS_DIR)).resolve()
    target_path = (outputs_dir / safe_name).resolve()

    if target_path.parent != outputs_dir:
        return jsonify({"success": False, "error": "Invalid file path."}), 400

    if not target_path.exists() or not target_path.is_file():
        return jsonify({"success": False, "error": "Requested MIDI file not found."}), 404

    return send_from_directory(
        directory=str(outputs_dir),
        path=safe_name,
        as_attachment=True,
        mimetype="audio/midi",
    )
