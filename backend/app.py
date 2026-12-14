"""Flask application factory and startup entry point."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request

from backend.routes import api_bp
from composition.composition_manager import CompositionManager
from config import (
    FLASK_DEBUG,
    FLASK_HOST,
    FLASK_PORT,
    MAX_REFERENCE_FILE_BYTES,
    OUTPUTS_DIR,
    STATIC_DIR,
    TEMPLATES_DIR,
    ensure_project_directories,
)
from generation.conditional_generator import ConditionalMusicGenerator
from generation.music_generator import MusicGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(
    generator: Any | None = None,
    conditional_generator: Any | None = None,
    load_model: bool = True,
    outputs_dir: Path = OUTPUTS_DIR,
) -> Flask:
    """Create and configure the Flask application, loading models once."""
    ensure_project_directories()
    app = Flask(
        __name__,
        template_folder=str(TEMPLATES_DIR),
        static_folder=str(STATIC_DIR),
    )
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-change-in-production")
    app.config["OUTPUTS_DIR"] = outputs_dir
    app.config["MAX_CONTENT_LENGTH"] = MAX_REFERENCE_FILE_BYTES
    allowed_origins = os.environ.get("ALLOWED_ORIGINS", "")

    @app.after_request
    def apply_security_headers(response: Any) -> Any:
        origin = request.headers.get("Origin", "")
        if allowed_origins and origin in [o.strip() for o in allowed_origins.split(",") if o.strip()]:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Headers"] = "Content-Type"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, PATCH, OPTIONS"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    if generator is not None:
        app.config["MUSIC_GENERATOR"] = generator
        app.config["MODEL_LOAD_ERROR"] = None
    elif load_model:
        try:
            app.config["MUSIC_GENERATOR"] = MusicGenerator()
            app.config["MODEL_LOAD_ERROR"] = None
        except Exception as exc:
            logger.error("Failed to initialize baseline MusicGenerator: %s", exc)
            app.config["MUSIC_GENERATOR"] = None
            app.config["MODEL_LOAD_ERROR"] = str(exc)
    else:
        app.config["MUSIC_GENERATOR"] = None
        app.config["MODEL_LOAD_ERROR"] = "Model loading disabled."

    if conditional_generator is not None:
        cond_gen = conditional_generator
    elif load_model:
        try:
            cond_gen = ConditionalMusicGenerator()
        except Exception as exc:
            logger.warning("ConditionalMusicGenerator unavailable: %s", exc)
            cond_gen = None
    else:
        cond_gen = None

    app.config["COMPOSITION_MANAGER"] = CompositionManager(
        generator=cond_gen,
        outputs_dir=outputs_dir,
    )

    app.register_blueprint(api_bp)

    @app.errorhandler(404)
    def not_found(_err: Any) -> tuple[Any, int]:
        return jsonify({"success": False, "error": "Resource not found."}), 404

    @app.errorhandler(413)
    def payload_too_large(_err: Any) -> tuple[Any, int]:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Uploaded file exceeds the 15 MB size limit.",
                }
            ),
            413,
        )

    @app.errorhandler(500)
    def internal_error(_err: Any) -> tuple[Any, int]:
        return jsonify({"success": False, "error": "Internal server error."}), 500

    return app


if __name__ == "__main__":
    flask_app = create_app()
    logger.info("Starting AI Music Composer at http://%s:%d", FLASK_HOST, FLASK_PORT)
    flask_app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
