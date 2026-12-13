"""Unit tests for the LSTM model architecture, training, saving, and predictions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from config import SEQUENCE_LENGTH, VOCAB_SIZE
from context.condition_encoder import CHORD_NONE_ID, build_condition_inputs
from model.architecture import build_lstm_model
from model.conditional_architecture import build_conditional_lstm_model
from model.model_registry import list_registered_models
from model.train import train_model


def test_model_architecture_shapes() -> None:
    model = build_lstm_model()
    assert model.input_shape == (None, SEQUENCE_LENGTH)
    assert model.output_shape == (None, VOCAB_SIZE)

    dummy_x = np.zeros((2, SEQUENCE_LENGTH), dtype=np.int32)
    preds = model.predict(dummy_x, verbose=0)
    assert preds.shape == (2, VOCAB_SIZE)
    np.testing.assert_allclose(np.sum(preds, axis=1), np.ones(2), atol=1e-5)


def test_model_training_save_and_reload(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    seq_len = 10
    x_train = rng.integers(0, VOCAB_SIZE, size=(32, seq_len), dtype=np.int32)
    y_train = rng.integers(0, VOCAB_SIZE, size=(32,), dtype=np.int32)
    x_val = rng.integers(0, VOCAB_SIZE, size=(16, seq_len), dtype=np.int32)
    y_val = rng.integers(0, VOCAB_SIZE, size=(16,), dtype=np.int32)

    train_npz = tmp_path / "train.npz"
    val_npz = tmp_path / "val.npz"
    np.savez_compressed(train_npz, X=x_train, y=y_train)
    np.savez_compressed(val_npz, X=x_val, y=y_val)

    model_path = tmp_path / "music_model.keras"
    config_path = tmp_path / "model_config.json"
    history_path = tmp_path / "training_history.json"

    history = train_model(
        train_path=train_npz,
        val_path=val_npz,
        model_path=model_path,
        config_path=config_path,
        history_path=history_path,
        batch_size=8,
        epochs=2,
        patience=2,
    )

    assert "loss" in history
    assert len(history["loss"]) == 2
    assert model_path.exists()
    assert config_path.exists()
    assert history_path.exists()

    reloaded = tf.keras.models.load_model(model_path)
    preds = reloaded.predict(x_val[:3], verbose=0)
    assert preds.shape == (3, VOCAB_SIZE)
    assert np.all(np.isfinite(preds))
    np.testing.assert_allclose(np.sum(preds, axis=1), np.ones(3), atol=1e-5)


def test_conditional_lstm_architecture_and_registry(tmp_path: Path) -> None:
    model = build_conditional_lstm_model(sequence_length=10)
    assert model.output_shape == (None, VOCAB_SIZE)

    cond = build_condition_inputs("Folk", "Calm", "Medium", 110, chord_id=CHORD_NONE_ID, batch_size=2)
    cond["note_sequence"] = np.zeros((2, 10), dtype=np.int32)
    preds = model(cond, training=False).numpy()
    assert preds.shape == (2, VOCAB_SIZE)
    assert np.all(np.isfinite(preds))
    np.testing.assert_allclose(np.sum(preds, axis=1), np.ones(2), atol=1e-5)

    saved_path = tmp_path / "conditional.keras"
    model.save(saved_path)
    reloaded = tf.keras.models.load_model(saved_path)
    reloaded_preds = reloaded(cond, training=False).numpy()
    np.testing.assert_allclose(preds, reloaded_preds, atol=1e-5)

    models = list_registered_models()
    assert any(m["id"] == "baseline_lstm" for m in models)
    assert any(m["id"] == "conditional_lstm" for m in models)
