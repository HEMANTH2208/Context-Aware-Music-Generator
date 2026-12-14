"""Model registry for discovering and loading Transformer, Conditional LSTM, and Baseline LSTM."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from config import (
    ARTIFACTS_DIR,
    CONDITIONAL_MODEL_CONFIG_PATH,
    CONDITIONAL_MODEL_PATH,
    MODEL_CONFIG_PATH,
    MODEL_PATH,
)

logger = logging.getLogger(__name__)

TRANSFORMER_MODEL_ID: str = "decoder_transformer"
CONDITIONAL_MODEL_ID: str = "conditional_lstm"
BASELINE_MODEL_ID: str = "baseline_lstm"

TRANSFORMER_MODEL_PATH: Path = ARTIFACTS_DIR / "decoder_transformer.pt"
TRANSFORMER_CONFIG_PATH: Path = ARTIFACTS_DIR / "transformer_config.json"
REMI_TOKENIZER_PATH: Path = ARTIFACTS_DIR / "remi_tokenizer.json"


def list_registered_models() -> list[dict[str, Any]]:
    """Return metadata and availability for all registered model versions."""
    return [
        {
            "id": TRANSFORMER_MODEL_ID,
            "name": "Decoder-Only Music Transformer (REMI)",
            "framework": "pytorch",
            "path": str(TRANSFORMER_MODEL_PATH),
            "config_path": str(TRANSFORMER_CONFIG_PATH),
            "available": (
                TRANSFORMER_MODEL_PATH.exists()
                and TRANSFORMER_CONFIG_PATH.exists()
                and REMI_TOKENIZER_PATH.exists()
            ),
            "supports_conditioning_inputs": True,
            "supports_reference_notes": True,
            "training_dataset": "Nottingham MIDI Dataset (Folk, REMI tokenized)",
        },
        {
            "id": CONDITIONAL_MODEL_ID,
            "name": "Conditional Context LSTM (Fallback)",
            "framework": "tensorflow",
            "path": str(CONDITIONAL_MODEL_PATH),
            "config_path": str(CONDITIONAL_MODEL_CONFIG_PATH),
            "available": (
                CONDITIONAL_MODEL_PATH.exists() and CONDITIONAL_MODEL_CONFIG_PATH.exists()
            ),
            "supports_conditioning_inputs": True,
            "supports_reference_notes": False,
            "training_dataset": "Nottingham MIDI Dataset (Folk + fallback conditioning)",
        },
        {
            "id": BASELINE_MODEL_ID,
            "name": "Baseline Melody LSTM (Legacy)",
            "framework": "tensorflow",
            "path": str(MODEL_PATH),
            "config_path": str(MODEL_CONFIG_PATH),
            "available": MODEL_PATH.exists() and MODEL_CONFIG_PATH.exists(),
            "supports_conditioning_inputs": False,
            "supports_reference_notes": False,
            "training_dataset": "Nottingham MIDI Dataset (Folk)",
        },
    ]


def get_active_model_id() -> str:
    """Return the preferred available model ID (Transformer primary, LSTM fallback)."""
    if (
        TRANSFORMER_MODEL_PATH.exists()
        and TRANSFORMER_CONFIG_PATH.exists()
        and REMI_TOKENIZER_PATH.exists()
    ):
        return TRANSFORMER_MODEL_ID
    if CONDITIONAL_MODEL_PATH.exists() and CONDITIONAL_MODEL_CONFIG_PATH.exists():
        return CONDITIONAL_MODEL_ID
    return BASELINE_MODEL_ID


def load_registered_model(
    model_id: str | None = None,
) -> tuple[str, Any, dict[str, Any]]:
    """Load a registered PyTorch Transformer or TensorFlow LSTM model by ID."""
    target_id = model_id or get_active_model_id()

    if target_id == TRANSFORMER_MODEL_ID:
        import torch
        from model.transformer_architecture import (
            DecoderOnlyMusicTransformer,
            TransformerConfig,
        )

        if not TRANSFORMER_MODEL_PATH.exists() or not TRANSFORMER_CONFIG_PATH.exists():
            raise FileNotFoundError(
                f"Transformer artifacts not found at {TRANSFORMER_MODEL_PATH}"
            )
        checkpoint = torch.load(TRANSFORMER_MODEL_PATH, map_location="cpu", weights_only=False)
        with TRANSFORMER_CONFIG_PATH.open("r", encoding="utf-8") as fh:
            config_data = json.load(fh)
        t_cfg = TransformerConfig(**checkpoint["config"])
        model = DecoderOnlyMusicTransformer(t_cfg)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        logger.info("Loaded model '%s' from %s", target_id, TRANSFORMER_MODEL_PATH)
        return target_id, model, config_data

    import tensorflow as tf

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
