"""Training pipeline for the versioned Conditional LSTM model.

Fallback conditioning strategy:
The Nottingham MIDI dataset contains folk tunes without per-file mood or
multi-genre labels. Therefore, all Nottingham training samples are honestly
assigned genre='Folk' and fallback conditioning defaults (mood='Calm',
energy='Medium', tempo=110 BPM, chord=NONE) rather than fabricating labels.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    BATCH_SIZE,
    CONDITIONAL_HISTORY_PATH,
    CONDITIONAL_LOSS_PLOT_PATH,
    CONDITIONAL_MODEL_CONFIG_PATH,
    CONDITIONAL_MODEL_PATH,
    EARLY_STOPPING_PATIENCE,
    EMBEDDING_DIM,
    LEARNING_RATE,
    LSTM_UNITS,
    MAX_EPOCHS,
    MAX_PITCH,
    MIN_PITCH,
    REST_TOKEN_ID,
    TRAIN_DATA_PATH,
    VAL_DATA_PATH,
    VOCAB_SIZE,
    ensure_project_directories,
)
from context.condition_encoder import CHORD_NONE_ID, build_condition_inputs
from model.conditional_architecture import build_conditional_lstm_model
from model.train import load_sequence_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _build_nottingham_condition_dict(
    x_seq: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build honest fallback conditioning inputs for Nottingham Folk sequences."""
    batch_size = len(x_seq)
    cond = build_condition_inputs(
        genre="Folk",
        mood="Calm",
        energy="Medium",
        tempo_bpm=110.0,
        chord_id=CHORD_NONE_ID,
        batch_size=batch_size,
    )
    cond["note_sequence"] = x_seq
    return cond


def _save_conditional_loss_plot(
    history_dict: dict[str, list[float]],
    plot_path: Path = CONDITIONAL_LOSS_PLOT_PATH,
) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history_dict.get("loss", [])) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history_dict.get("loss", []), label="Training Loss")
    if "val_loss" in history_dict:
        ax.plot(epochs, history_dict["val_loss"], label="Validation Loss")
    ax.set_title("Conditional LSTM Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Sparse Categorical Crossentropy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def train_conditional_model(
    train_path: Path = TRAIN_DATA_PATH,
    val_path: Path = VAL_DATA_PATH,
    model_path: Path = CONDITIONAL_MODEL_PATH,
    config_path: Path = CONDITIONAL_MODEL_CONFIG_PATH,
    history_path: Path = CONDITIONAL_HISTORY_PATH,
    batch_size: int = BATCH_SIZE,
    epochs: int = 10,
    patience: int = EARLY_STOPPING_PATIENCE,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Train and persist the versioned Conditional LSTM without overwriting baseline artifacts."""
    ensure_project_directories()
    x_train, y_train = load_sequence_split(train_path)
    x_val, y_val = load_sequence_split(val_path)

    if max_samples is not None:
        x_train = x_train[:max_samples]
        y_train = y_train[:max_samples]
        x_val = x_val[: max(1, max_samples // 5)]
        y_val = y_val[: max(1, max_samples // 5)]

    seq_len = int(x_train.shape[1])
    model = build_conditional_lstm_model(sequence_length=seq_len)

    train_inputs = _build_nottingham_condition_dict(x_train)
    val_inputs = _build_nottingham_condition_dict(x_val)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_inputs,
        y_train,
        validation_data=(val_inputs, y_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    model.save(model_path)

    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump(history_dict, fh, indent=2)

    cfg = {
        "model_version": "conditional_lstm_v1",
        "vocab_size": VOCAB_SIZE,
        "sequence_length": seq_len,
        "pitch_range": [MIN_PITCH, MAX_PITCH],
        "rest_token_id": REST_TOKEN_ID,
        "embedding_dim": EMBEDDING_DIM,
        "lstm_units": LSTM_UNITS,
        "dataset": "Nottingham MIDI Dataset (Folk)",
        "conditioning_fallback": (
            "Trained with genre='Folk' and fallback mood/energy/chord defaults; "
            "non-Folk genres and mood/harmony controls use music-theory conditioning."
        ),
        "training": {
            "learning_rate": LEARNING_RATE,
            "batch_size": batch_size,
            "epochs": epochs,
        },
    }
    with config_path.open("w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)

    _save_conditional_loss_plot(history_dict)
    logger.info("Saved Conditional LSTM artifacts to %s", model_path)
    return history_dict


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Conditional LSTM model.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train_conditional_model(
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        max_samples=args.max_samples,
    )
