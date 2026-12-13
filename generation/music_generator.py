"""Autoregressive LSTM music generation engine."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from config import (
    BEATS_PER_STEP,
    DEFAULT_NUM_NOTES,
    DEFAULT_TEMPERATURE,
    DEFAULT_TEMPO,
    MAX_NUM_NOTES,
    MAX_TEMPO,
    MIN_NUM_NOTES,
    MIN_TEMPO,
    MODEL_CONFIG_PATH,
    MODEL_PATH,
    NOTE_DURATION_RATIO,
    NOTE_MAPPING_PATH,
    OUTPUTS_DIR,
    TRAIN_DATA_PATH,
)
from generation.midi_exporter import export_tokens_to_midi
from generation.sampler import sample_next_token, validate_temperature
from preprocessing.sequence_encoder import load_note_mapping

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def validate_generation_params(
    num_notes: int = DEFAULT_NUM_NOTES,
    temperature: float = DEFAULT_TEMPERATURE,
    tempo: int = DEFAULT_TEMPO,
    random_seed: int | None = None,
) -> tuple[int, float, int, int | None]:
    """Validate and normalize user-supplied generation parameters."""
    if isinstance(num_notes, bool) or not isinstance(num_notes, int):
        raise ValueError("num_notes must be an integer.")
    if num_notes < MIN_NUM_NOTES or num_notes > MAX_NUM_NOTES:
        raise ValueError(
            f"num_notes must be between {MIN_NUM_NOTES} and {MAX_NUM_NOTES}, got {num_notes}."
        )

    validated_temp = validate_temperature(temperature)

    if isinstance(tempo, bool) or not isinstance(tempo, int):
        raise ValueError("tempo must be an integer.")
    if tempo < MIN_TEMPO or tempo > MAX_TEMPO:
        raise ValueError(
            f"tempo must be between {MIN_TEMPO} and {MAX_TEMPO} BPM, got {tempo}."
        )

    if random_seed is not None:
        if isinstance(random_seed, bool) or not isinstance(random_seed, int):
            raise ValueError("random_seed must be an integer or None.")

    return num_notes, validated_temp, tempo, random_seed


class MusicGenerator:
    """Loads the trained LSTM model once and generates melodies autoregressively."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        config_path: Path = MODEL_CONFIG_PATH,
        mapping_path: Path = NOTE_MAPPING_PATH,
        seed_data_path: Path = TRAIN_DATA_PATH,
    ) -> None:
        self.model_path = model_path
        self.config_path = config_path
        self.mapping_path = mapping_path
        self.seed_data_path = seed_data_path

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not config_path.exists():
            raise FileNotFoundError(f"Model config not found: {config_path}")
        if not mapping_path.exists():
            raise FileNotFoundError(f"Note mapping not found: {mapping_path}")
        if not seed_data_path.exists():
            raise FileNotFoundError(f"Seed dataset not found: {seed_data_path}")

        self.model: tf.keras.Model = tf.keras.models.load_model(model_path)
        with config_path.open("r", encoding="utf-8") as fh:
            self.model_config: dict[str, Any] = json.load(fh)
        self.mapping: dict[str, Any] = load_note_mapping(mapping_path)

        with np.load(seed_data_path) as data:
            self.seed_sequences: np.ndarray = data["X"]
        if len(self.seed_sequences) == 0:
            raise ValueError(f"Seed dataset is empty: {seed_data_path}")

        self.sequence_length = int(self.model_config["sequence_length"])
        grid_cfg = self.model_config.get("rhythmic_grid", {})
        self.beats_per_step = float(grid_cfg.get("beats_per_step", BEATS_PER_STEP))
        self.duration_ratio = float(
            grid_cfg.get("note_duration_ratio", NOTE_DURATION_RATIO)
        )

        logger.info(
            "MusicGenerator initialized (seq_len=%d, vocab=%d, seed_pool=%d)",
            self.sequence_length,
            self.model_config["vocab_size"],
            len(self.seed_sequences),
        )

    def select_seed_sequence(self, rng: np.random.Generator) -> list[int]:
        """Randomly select a valid seed sequence from the training data pool."""
        idx = int(rng.integers(0, len(self.seed_sequences)))
        seed = self.seed_sequences[idx]
        if len(seed) != self.sequence_length:
            raise ValueError(
                f"Seed length {len(seed)} does not match model sequence_length {self.sequence_length}."
            )
        return [int(tok) for tok in seed]

    def generate_tokens(
        self,
        num_notes: int = DEFAULT_NUM_NOTES,
        temperature: float = DEFAULT_TEMPERATURE,
        random_seed: int | None = None,
    ) -> list[int]:
        """Autoregressively generate num_notes tokens using temperature sampling."""
        num_notes, validated_temp, _, validated_seed = validate_generation_params(
            num_notes=num_notes,
            temperature=temperature,
            tempo=DEFAULT_TEMPO,
            random_seed=random_seed,
        )
        rng = np.random.default_rng(validated_seed)
        window = self.select_seed_sequence(rng)
        generated: list[int] = []

        for _ in range(num_notes):
            input_batch = np.asarray([window], dtype=np.int32)
            probs = self.model(input_batch, training=False).numpy()[0]
            next_token = sample_next_token(probs, temperature=validated_temp, rng=rng)
            generated.append(next_token)
            window = window[1:] + [next_token]

        return generated

    def generate_melody(
        self,
        num_notes: int = DEFAULT_NUM_NOTES,
        temperature: float = DEFAULT_TEMPERATURE,
        tempo: int = DEFAULT_TEMPO,
        random_seed: int | None = None,
        output_dir: Path = OUTPUTS_DIR,
    ) -> dict[str, Any]:
        """Generate a melody, export it to MIDI, and return metadata + note events."""
        num_notes, validated_temp, validated_tempo, validated_seed = (
            validate_generation_params(
                num_notes=num_notes,
                temperature=temperature,
                tempo=tempo,
                random_seed=random_seed,
            )
        )

        tokens = self.generate_tokens(
            num_notes=num_notes,
            temperature=validated_temp,
            random_seed=validated_seed,
        )

        midi_path, note_events = export_tokens_to_midi(
            token_ids=tokens,
            mapping=self.mapping,
            tempo_bpm=validated_tempo,
            output_dir=output_dir,
            beats_per_step=self.beats_per_step,
            duration_ratio=self.duration_ratio,
        )

        return {
            "filename": midi_path.name,
            "midi_path": str(midi_path),
            "tempo": validated_tempo,
            "temperature": validated_temp,
            "num_notes": num_notes,
            "note_events": note_events,
        }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a melody MIDI using the trained LSTM.")
    parser.add_argument("--num-notes", type=int, default=DEFAULT_NUM_NOTES)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--tempo", type=int, default=DEFAULT_TEMPO)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    generator = MusicGenerator()
    result = generator.generate_melody(
        num_notes=args.num_notes,
        temperature=args.temperature,
        tempo=args.tempo,
        random_seed=args.seed,
        output_dir=args.output_dir,
    )
    audible = sum(1 for e in result["note_events"] if not e["is_rest"])
    logger.info(
        "Generated %s (%d tokens, %d audible notes, tempo=%d BPM, temp=%.2f)",
        result["midi_path"],
        result["num_notes"],
        audible,
        result["tempo"],
        result["temperature"],
    )
