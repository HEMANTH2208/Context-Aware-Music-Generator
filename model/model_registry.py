"""Model registry for discovering and loading baseline and conditional LSTM models."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import tensorflow as tf

from config import (
    CONDITIONAL_MODEL_CONFIG_PATH,
    CONDITIONAL_MODEL_PATH,
    MODEL_CONFIG_PATH,
    MODEL_PATH,
)

logger = logging.getLogger(__name__)

BASELINE_MODEL_ID: str = "baseline_lstm"
CONDITIONAL_MODEL_ID: str = "conditional_lstm"


def list_registered_models() -> list[dict[str, Any]]:
    """Return metadata and availability for all registered model versions."""
    entries = [
        {
            "id": BASELINE_MODEL_ID,
            "name": "Baseline Melody LSTM",
            "path": str(MODEL_PATH),
            "config_path": str(MODEL_CONFIG_PATH),
            "available": MODEL_PATH.exists() and MODEL_CONFIG_PATH.exists(),
            "supports_conditioning_inputs": False,
            "training_dataset": "Nottingham MIDI Dataset (Folk)",
        },
        {
            "id": CONDITIONAL_MODEL_ID,
            "name": "Conditional Context LSTM",
            "path": str(CONDITIONAL_MODEL_PATH),
            "config_path": str(CONDITIONAL_MODEL_CONFIG_PATH),
            "available": (
                CONDITIONAL_MODEL_PATH.exists() and CONDITIONAL_MODEL_CONFIG_PATH.exists()
            ),
            "supports_conditioning_inputs": True,
            "training_dataset": "Nottingham MIDI Dataset (Folk + fallback conditioning)",
        },
    ]
    return entries


def get_active_model_id() -> str:
    """Return the preferred available model ID (conditional if trained, else baseline)."""
    if CONDITIONAL_MODEL_PATH.exists() and CONDITIONAL_MODEL_CONFIG_PATH.exists():
        return CONDITIONAL_MODEL_ID
    return BASELINE_MODEL_ID


def load_registered_model(
    model_id: str | None = None,
) -> tuple[str, tf.keras.Model, dict[str, Any]]:
    """Load a registered model and its config by ID."""
    target_id = model_id or get_active_model_id()

    if target_id == CONDITIONAL_MODEL_ID:
        model_path, config_path = CONDITIONAL_MODEL_PATH, CONDITIONAL_MODEL_CONFIG_PATH
    elif target_id == BASELINE_MODEL_ID:
        model_path, config_path = MODEL_PATH, MODEL_CONFIG_PATH
    else:
        raise ValueError(f"Unknown model_id: '{target_id}'")

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found for '{target_id}': {model_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Model config not found for '{target_id}': {config_path}")

    model = tf.keras.models.load_model(model_path)
    with Path(config_path).open("r", encoding="utf-8") as fh:
        config_data = json.load(fh)

    logger.info("Loaded model '%s' from %s", target_id, model_path)
    return target_id, model, config_data
