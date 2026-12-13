"""Conditional LSTM architecture supporting genre, mood, chord, energy, and tempo inputs."""

from __future__ import annotations

import tensorflow as tf

from config import EMBEDDING_DIM, LEARNING_RATE, LSTM_UNITS, SEQUENCE_LENGTH, VOCAB_SIZE
from context.condition_encoder import CHORD_VOCAB_SIZE
from context.context_mapper import SUPPORTED_GENRES, SUPPORTED_MOODS


def build_conditional_lstm_model(
    vocab_size: int = VOCAB_SIZE,
    sequence_length: int = SEQUENCE_LENGTH,
    embedding_dim: int = EMBEDDING_DIM,
    lstm_units: int = LSTM_UNITS,
    num_genres: int = len(SUPPORTED_GENRES),
    num_moods: int = len(SUPPORTED_MOODS),
    chord_vocab_size: int = CHORD_VOCAB_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> tf.keras.Model:
    """Build and compile the versioned Conditional LSTM model.

    Combines sequential note embeddings with projected conditioning embeddings
    (genre, mood, chord, energy, tempo) before the LSTM layer.
    """
    note_seq_in = tf.keras.Input(
        shape=(sequence_length,), dtype="int32", name="note_sequence"
    )
    genre_in = tf.keras.Input(shape=(1,), dtype="int32", name="genre_input")
    mood_in = tf.keras.Input(shape=(1,), dtype="int32", name="mood_input")
    chord_in = tf.keras.Input(shape=(1,), dtype="int32", name="chord_input")
    numeric_in = tf.keras.Input(shape=(2,), dtype="float32", name="numeric_input")

    note_emb = tf.keras.layers.Embedding(
        input_dim=vocab_size, output_dim=embedding_dim, name="note_embedding"
    )(note_seq_in)

    genre_emb = tf.keras.layers.Flatten()(
        tf.keras.layers.Embedding(num_genres, 8, name="genre_embedding")(genre_in)
    )
    mood_emb = tf.keras.layers.Flatten()(
        tf.keras.layers.Embedding(num_moods, 8, name="mood_embedding")(mood_in)
    )
    chord_emb = tf.keras.layers.Flatten()(
        tf.keras.layers.Embedding(chord_vocab_size, 16, name="chord_embedding")(chord_in)
    )
    num_proj = tf.keras.layers.Dense(8, activation="relu", name="numeric_projection")(
        numeric_in
    )

    cond_vec = tf.keras.layers.Concatenate(name="condition_concat")(
        [genre_emb, mood_emb, chord_emb, num_proj]
    )
    cond_encoded = tf.keras.layers.Dense(
        32, activation="relu", name="condition_encoder"
    )(cond_vec)
    cond_seq = tf.keras.layers.RepeatVector(
        sequence_length, name="condition_repeat"
    )(cond_encoded)

    merged_seq = tf.keras.layers.Concatenate(axis=-1, name="seq_condition_merge")(
        [note_emb, cond_seq]
    )
    lstm_out = tf.keras.layers.LSTM(lstm_units, name="conditional_lstm")(merged_seq)
    outputs = tf.keras.layers.Dense(
        vocab_size, activation="softmax", name="next_token_probs"
    )(lstm_out)

    model = tf.keras.Model(
        inputs={
            "note_sequence": note_seq_in,
            "genre_input": genre_in,
            "mood_input": mood_in,
            "chord_input": chord_in,
            "numeric_input": numeric_in,
        },
        outputs=outputs,
        name="ai_conditional_melody_lstm",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
