"""Centralized configuration for AI Melody Generator."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATASET_DIR: Path = PROJECT_ROOT / "dataset"
RAW_DATASET_DIR: Path = DATASET_DIR / "raw" / "nottingham"
PROCESSED_DATASET_DIR: Path = DATASET_DIR / "processed"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"
TEMPLATES_DIR: Path = FRONTEND_DIR / "templates"
STATIC_DIR: Path = FRONTEND_DIR / "static"

NOTTINGHAM_REPO_URL: str = "https://github.com/jukedeck/nottingham-dataset"
NOTTINGHAM_ARCHIVE_URL: str = (
    "https://github.com/jukedeck/nottingham-dataset/archive/refs/heads/master.zip"
)

MIN_PITCH: int = 48
MAX_PITCH: int = 84
NUM_PITCHES: int = MAX_PITCH - MIN_PITCH + 1  # 37 pitches (48..84 inclusive)
REST_TOKEN_NAME: str = "REST"
REST_TOKEN_ID: int = NUM_PITCHES  # 37
VOCAB_SIZE: int = NUM_PITCHES + 1  # 38 tokens

SEQUENCE_LENGTH: int = 50

# Rhythmic grid configuration
BEATS_PER_STEP: float = 0.5  # Half-beat (eighth-note) fixed grid
MIN_REST_STEPS: int = 1
MAX_CONSECUTIVE_RESTS: int = 8
NOTE_DURATION_RATIO: float = 0.85  # Slight separation between consecutive notes
DEFAULT_VELOCITY: int = 90

# Dataset split ratios (by source MIDI file)
TRAIN_SPLIT: float = 0.8
VAL_SPLIT: float = 0.1
TEST_SPLIT: float = 0.1
SPLIT_RANDOM_SEED: int = 42

# Model hyperparameters
EMBEDDING_DIM: int = 64
LSTM_UNITS: int = 128
BATCH_SIZE: int = 64
MAX_EPOCHS: int = 50
EARLY_STOPPING_PATIENCE: int = 5
LEARNING_RATE: float = 0.001

# Generation limits and defaults
DEFAULT_NUM_NOTES: int = 100
MIN_NUM_NOTES: int = 50
MAX_NUM_NOTES: int = 300

DEFAULT_TEMPERATURE: float = 0.8
MIN_TEMPERATURE: float = 0.5
MAX_TEMPERATURE: float = 1.5

DEFAULT_TEMPO: int = 100
MIN_TEMPO: int = 60
MAX_TEMPO: int = 160

# Artifact file paths (Baseline LSTM)
MODEL_PATH: Path = ARTIFACTS_DIR / "music_model.keras"
NOTE_MAPPING_PATH: Path = ARTIFACTS_DIR / "note_mapping.json"
MODEL_CONFIG_PATH: Path = ARTIFACTS_DIR / "model_config.json"
TRAINING_HISTORY_PATH: Path = ARTIFACTS_DIR / "training_history.json"
LOSS_PLOT_PATH: Path = ARTIFACTS_DIR / "training_loss.png"
ACCURACY_PLOT_PATH: Path = ARTIFACTS_DIR / "training_accuracy.png"
EVALUATION_PLOT_PATH: Path = ARTIFACTS_DIR / "evaluation_metrics.png"

# Artifact file paths (Conditional LSTM - versioned separately)
CONDITIONAL_MODEL_PATH: Path = ARTIFACTS_DIR / "conditional_music_model.keras"
CONDITIONAL_MODEL_CONFIG_PATH: Path = ARTIFACTS_DIR / "conditional_model_config.json"
CONDITIONAL_HISTORY_PATH: Path = ARTIFACTS_DIR / "conditional_training_history.json"
CONDITIONAL_LOSS_PLOT_PATH: Path = ARTIFACTS_DIR / "conditional_training_loss.png"

# Reference uploads and composition state
TEMP_UPLOADS_DIR: Path = OUTPUTS_DIR / "tmp_uploads"
MAX_REFERENCE_FILE_BYTES: int = 15 * 1024 * 1024  # 15 MB
ALLOWED_REFERENCE_EXTENSIONS: tuple[str, ...] = (".mid", ".midi", ".mp3", ".wav")

# Processed dataset file paths
TRAIN_DATA_PATH: Path = PROCESSED_DATASET_DIR / "train_sequences.npz"
VAL_DATA_PATH: Path = PROCESSED_DATASET_DIR / "val_sequences.npz"
TEST_DATA_PATH: Path = PROCESSED_DATASET_DIR / "test_sequences.npz"
DATASET_METADATA_PATH: Path = PROCESSED_DATASET_DIR / "dataset_metadata.json"

# Flask server settings
FLASK_HOST: str = os.environ.get("FLASK_HOST", "127.0.0.1")
FLASK_PORT: int = int(os.environ.get("FLASK_PORT", "5000"))
FLASK_DEBUG: bool = os.environ.get("FLASK_DEBUG", "false").lower() == "true"


@dataclass(frozen=True)
class GenerationLimits:
    """Validated bounds for music generation parameters."""

    min_notes: int = MIN_NUM_NOTES
    max_notes: int = MAX_NUM_NOTES
    default_notes: int = DEFAULT_NUM_NOTES
    min_temperature: float = MIN_TEMPERATURE
    max_temperature: float = MAX_TEMPERATURE
    default_temperature: float = DEFAULT_TEMPERATURE
    min_tempo: int = MIN_TEMPO
    max_tempo: int = MAX_TEMPO
    default_tempo: int = DEFAULT_TEMPO


def ensure_project_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (
        RAW_DATASET_DIR,
        PROCESSED_DATASET_DIR,
        ARTIFACTS_DIR,
        OUTPUTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
