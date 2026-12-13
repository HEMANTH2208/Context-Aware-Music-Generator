"""Training pipeline for the AI Melody Generator LSTM model."""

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
    ACCURACY_PLOT_PATH,
    BATCH_SIZE,
    BEATS_PER_STEP,
    EARLY_STOPPING_PATIENCE,
    EMBEDDING_DIM,
    LEARNING_RATE,
    LOSS_PLOT_PATH,
    LSTM_UNITS,
    MAX_CONSECUTIVE_RESTS,
    MAX_EPOCHS,
    MAX_PITCH,
    MIN_PITCH,
    MODEL_CONFIG_PATH,
    MODEL_PATH,
    NOTE_DURATION_RATIO,
    REST_TOKEN_ID,
    SEQUENCE_LENGTH,
    TRAIN_DATA_PATH,
    TRAINING_HISTORY_PATH,
    VAL_DATA_PATH,
    VOCAB_SIZE,
    ensure_project_directories,
)
from model.architecture import build_lstm_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_sequence_split(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load X and y arrays from a processed .npz split file."""
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Processed dataset split not found: {npz_path}. "
            "Run 'python -m preprocessing.prepare_dataset' first."
        )
    with np.load(npz_path) as data:
        return data["X"], data["y"]


def save_training_plots(
    history_dict: dict[str, list[float]],
    loss_path: Path = LOSS_PLOT_PATH,
    accuracy_path: Path = ACCURACY_PLOT_PATH,
) -> None:
    """Plot and save training/validation loss and accuracy curves."""
    loss_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history_dict.get("loss", [])) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history_dict.get("loss", []), label="Training Loss")
    if "val_loss" in history_dict:
        ax.plot(epochs, history_dict["val_loss"], label="Validation Loss")
    ax.set_title("LSTM Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Sparse Categorical Crossentropy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(loss_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history_dict.get("accuracy", []), label="Training Accuracy")
    if "val_accuracy" in history_dict:
        ax.plot(epochs, history_dict["val_accuracy"], label="Validation Accuracy")
    ax.set_title("LSTM Training and Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(accuracy_path, dpi=150)
    plt.close(fig)
    logger.info("Saved training plots to %s and %s", loss_path, accuracy_path)


def build_model_config(
    vocab_size: int = VOCAB_SIZE,
    sequence_length: int = SEQUENCE_LENGTH,
    embedding_dim: int = EMBEDDING_DIM,
    lstm_units: int = LSTM_UNITS,
    batch_size: int = BATCH_SIZE,
    max_epochs: int = MAX_EPOCHS,
    learning_rate: float = LEARNING_RATE,
) -> dict[str, Any]:
    """Create the model_config.json payload used as the inference source of truth."""
    return {
        "vocab_size": vocab_size,
        "sequence_length": sequence_length,
        "pitch_range": [MIN_PITCH, MAX_PITCH],
        "rest_token_id": REST_TOKEN_ID,
        "embedding_dim": embedding_dim,
        "lstm_units": lstm_units,
        "training": {
            "optimizer": "adam",
            "learning_rate": learning_rate,
            "loss": "sparse_categorical_crossentropy",
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        },
        "rhythmic_grid": {
            "beats_per_step": BEATS_PER_STEP,
            "max_consecutive_rests": MAX_CONSECUTIVE_RESTS,
            "note_duration_ratio": NOTE_DURATION_RATIO,
        },
    }


def train_model(
    train_path: Path = TRAIN_DATA_PATH,
    val_path: Path = VAL_DATA_PATH,
    model_path: Path = MODEL_PATH,
    config_path: Path = MODEL_CONFIG_PATH,
    history_path: Path = TRAINING_HISTORY_PATH,
    batch_size: int = BATCH_SIZE,
    epochs: int = MAX_EPOCHS,
    patience: int = EARLY_STOPPING_PATIENCE,
) -> dict[str, Any]:
    """Train the LSTM model on prepared datasets and persist all training artifacts."""
    ensure_project_directories()
    x_train, y_train = load_sequence_split(train_path)
    x_val, y_val = load_sequence_split(val_path)

    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError("Training and validation datasets must be non-empty.")

    seq_len = int(x_train.shape[1])
    logger.info(
        "Loaded train=%s, val=%s (sequence_length=%d)",
        x_train.shape,
        x_val.shape,
        seq_len,
    )

    model = build_lstm_model(sequence_length=seq_len)
    model.summary(print_fn=logger.info)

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
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    # Ensure the best restored weights are saved to model_path
    model.save(model_path)
    logger.info("Saved trained model to %s", model_path)

    history_dict: dict[str, list[float]] = {
        k: [float(v) for v in vals] for k, vals in history.history.items()
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump(history_dict, fh, indent=2)

    model_config = build_model_config(
        sequence_length=seq_len,
        batch_size=batch_size,
        max_epochs=epochs,
    )
    with config_path.open("w", encoding="utf-8") as fh:
        json.dump(model_config, fh, indent=2)

    save_training_plots(history_dict)

    best_val_loss = min(history_dict.get("val_loss", [float("inf")]))
    best_val_acc = max(history_dict.get("val_accuracy", [0.0]))
    logger.info(
        "Training complete. Best val_loss=%.4f, best val_accuracy=%.4f",
        best_val_loss,
        best_val_acc,
    )
    return history_dict


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the AI Melody Generator LSTM.")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train_model(
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
    )
