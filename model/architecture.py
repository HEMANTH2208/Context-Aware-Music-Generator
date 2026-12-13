"""LSTM model architecture definition for monophonic melody generation."""

from __future__ import annotations

import tensorflow as tf

from config import (
    EMBEDDING_DIM,
    LEARNING_RATE,
    LSTM_UNITS,
    SEQUENCE_LENGTH,
    VOCAB_SIZE,
)


def build_lstm_model(
    vocab_size: int = VOCAB_SIZE,
    sequence_length: int = SEQUENCE_LENGTH,
    embedding_dim: int = EMBEDDING_DIM,
    lstm_units: int = LSTM_UNITS,
    learning_rate: float = LEARNING_RATE,
) -> tf.keras.Model:
    """Build and compile the Embedding -> LSTM -> Dense(softmax) melody model."""
    inputs = tf.keras.Input(shape=(sequence_length,), dtype="int32", name="token_sequence")
    x = tf.keras.layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        name="note_embedding",
    )(inputs)
    x = tf.keras.layers.LSTM(lstm_units, name="melody_lstm")(x)
    outputs = tf.keras.layers.Dense(
        vocab_size,
        activation="softmax",
        name="next_token_probs",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ai_melody_lstm")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
