"""Evaluation module for the trained LSTM melody generator."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    DEFAULT_TEMPERATURE,
    EVALUATION_PLOT_PATH,
    MODEL_CONFIG_PATH,
    MODEL_PATH,
    NOTE_MAPPING_PATH,
    TEST_DATA_PATH,
    VAL_DATA_PATH,
)
from generation.sampler import sample_next_token
from model.train import load_sequence_split
from preprocessing.sequence_encoder import load_note_mapping

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _max_consecutive_run(tokens: list[int]) -> int:
    """Return the longest consecutive repetition run in a token sequence."""
    if not tokens:
        return 0
    max_run = 1
    current_run = 1
    for prev, curr in zip(tokens, tokens[1:]):
        if curr == prev:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 1
    return max_run


def _inspect_generated_quality(
    model: tf.keras.Model,
    seed_pool: np.ndarray,
    rest_token_id: int,
    num_samples: int = 5,
    gen_length: int = 100,
    temperature: float = DEFAULT_TEMPERATURE,
) -> dict[str, Any]:
    """Generate sample sequences and compute musical diversity/repetition metrics."""
    rng = np.random.default_rng(42)
    all_generated: list[int] = []
    max_runs: list[int] = []
    unique_ratios: list[float] = []

    for i in range(num_samples):
        seed_idx = int(rng.integers(0, len(seed_pool)))
        window = list(map(int, seed_pool[seed_idx]))
        generated: list[int] = []
        for _ in range(gen_length):
            probs = model(np.asarray([window], dtype=np.int32), training=False).numpy()[0]
            next_tok = sample_next_token(probs, temperature=temperature, rng=rng)
            generated.append(next_tok)
            window = window[1:] + [next_tok]

        all_generated.extend(generated)
        max_runs.append(_max_consecutive_run(generated))
        unique_ratios.append(len(set(generated)) / len(generated))

    rest_freq = (
        all_generated.count(rest_token_id) / len(all_generated)
        if all_generated
        else 0.0
    )
    pitch_counts = Counter(t for t in all_generated if t != rest_token_id)

    return {
        "num_samples": num_samples,
        "tokens_per_sample": gen_length,
        "mean_unique_token_ratio": round(float(np.mean(unique_ratios)), 4),
        "max_consecutive_repetition": int(max(max_runs)) if max_runs else 0,
        "rest_frequency": round(float(rest_freq), 4),
        "unique_pitches_used": len(pitch_counts),
        "most_common_tokens": Counter(all_generated).most_common(10),
    }


def _save_evaluation_plot(
    pred_counts: Counter[int],
    true_counts: Counter[int],
    vocab_size: int,
    output_path: Path = EVALUATION_PLOT_PATH,
) -> None:
    """Plot predicted vs ground-truth token distribution on the test set."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokens = list(range(vocab_size))
    true_vals = [true_counts.get(t, 0) for t in tokens]
    pred_vals = [pred_counts.get(t, 0) for t in tokens]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(vocab_size)
    ax.bar(x - 0.2, true_vals, width=0.4, label="Ground Truth", alpha=0.8)
    ax.bar(x + 0.2, pred_vals, width=0.4, label="Argmax Predictions", alpha=0.8)
    ax.set_title("Test Set Token Distribution: Ground Truth vs Predictions")
    ax.set_xlabel("Token ID (0-36: MIDI 48-84, 37: REST)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved evaluation plot to %s", output_path)


def evaluate_model(
    model_path: Path = MODEL_PATH,
    config_path: Path = MODEL_CONFIG_PATH,
    mapping_path: Path = NOTE_MAPPING_PATH,
    val_path: Path = VAL_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
) -> dict[str, Any]:
    """Evaluate the saved LSTM model on validation and test sets and inspect generations."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. Run 'python -m model.train' first."
        )

    model = tf.keras.models.load_model(model_path)
    with config_path.open("r", encoding="utf-8") as fh:
        model_config = json.load(fh)
    mapping = load_note_mapping(mapping_path)

    x_val, y_val = load_sequence_split(val_path)
    x_test, y_test = load_sequence_split(test_path)

    val_loss, val_acc = model.evaluate(x_val, y_val, batch_size=128, verbose=0)
    test_loss, test_acc = model.evaluate(x_test, y_test, batch_size=128, verbose=0)

    test_probs = model.predict(x_test, batch_size=128, verbose=0)
    pred_classes = np.argmax(test_probs, axis=1)
    pred_counts = Counter(int(c) for c in pred_classes)
    true_counts = Counter(int(t) for t in y_test)

    vocab_size = int(model_config["vocab_size"])
    rest_token_id = int(mapping["rest_token_id"])
    _save_evaluation_plot(pred_counts, true_counts, vocab_size)

    gen_quality = _inspect_generated_quality(
        model=model,
        seed_pool=x_test,
        rest_token_id=rest_token_id,
    )

    report: dict[str, Any] = {
        "validation_loss": round(float(val_loss), 4),
        "validation_accuracy": round(float(val_acc), 4),
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(float(test_acc), 4),
        "unique_predicted_classes_argmax": len(pred_counts),
        "vocab_size": vocab_size,
        "generation_quality": gen_quality,
    }

    logger.info("=== Model Evaluation Report ===")
    logger.info("Validation Loss / Acc : %.4f / %.4f", val_loss, val_acc)
    logger.info("Test Loss / Acc       : %.4f / %.4f", test_loss, test_acc)
    logger.info(
        "Argmax Unique Classes : %d / %d", len(pred_counts), vocab_size
    )
    logger.info("Generation Quality    : %s", gen_quality)
    return report


if __name__ == "__main__":
    evaluate_model()
