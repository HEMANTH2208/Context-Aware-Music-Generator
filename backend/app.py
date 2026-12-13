"""Flask application factory and startup entry point."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from flask import Flask, jsonify

from backend.routes import api_bp
from config import (
    FLASK_DEBUG,
    FLASK_HOST,
    FLASK_PORT,
    OUTPUTS_DIR,
    STATIC_DIR,
    TEMPLATES_DIR,
    ensure_project_directories,
)
from generation.music_generator import MusicGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(
    generator: Any | None = None,
    load_model: bool = True,
    outputs_dir: Path = OUTPUTS_DIR,
) -> Flask:
    """Create and configure the Flask application, loading the LSTM model once."""
    ensure_project_directories()
    app = Flask(
        __name__,
        template_folder=str(TEMPLATES_DIR),
        static_folder=str(STATIC_DIR),
    )
    app.config["OUTPUTS_DIR"] = outputs_dir

    if generator is not None:
        app.config["MUSIC_GENERATOR"] = generator
        app.config["MODEL_LOAD_ERROR"] = None
    elif load_model:
        try:
            app.config["MUSIC_GENERATOR"] = MusicGenerator()
            app.config["MODEL_LOAD_ERROR"] = None
        except Exception as exc:
            logger.error("Failed to initialize MusicGenerator: %s", exc)
            app.config["MUSIC_GENERATOR"] = None
            app.config["MODEL_LOAD_ERROR"] = str(exc)
    else:
        app.config["MUSIC_GENERATOR"] = None
        app.config["MODEL_LOAD_ERROR"] = "Model loading disabled."

    app.register_blueprint(api_bp)

    @app.errorhandler(404)
    def not_found(_err: Any) -> tuple[Any, int]:
        return jsonify({"success": False, "error": "Resource not found."}), 404

    @app.errorhandler(500)
    def internal_error(_err: Any) -> tuple[Any, int]:
        return jsonify({"success": False, "error": "Internal server error."}), 500

    return app


if __name__ == "__main__":
    flask_app = create_app()
    logger.info("Starting AI Melody Generator at http://%s:%d", FLASK_HOST, FLASK_PORT)
    flask_app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
