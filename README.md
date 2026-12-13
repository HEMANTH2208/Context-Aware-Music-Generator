# AI Melody Generator

A full-stack, modular AI-powered monophonic melody generation application built with TensorFlow/Keras (LSTM), `pretty_midi`, Flask, Vanilla JavaScript, and Tone.js.

## Overview

AI Melody Generator learns musical note sequences from the **Nottingham MIDI Dataset** using a custom-trained LSTM neural network and generates new monophonic melodies autoregressively. Users can control sequence length, sampling temperature, and tempo through a web interface, preview melodies directly in the browser with Tone.js, and download standard `.mid` files.

## Features

- **Automatic Dataset Management**: Checks `dataset/raw/nottingham/`, downloads and verifies the official Nottingham MIDI Dataset ZIP archive when missing, extracts it safely, and supports manually supplied local MIDI directories.
- **Deterministic MIDI Preprocessing**: Extracts monophonic melody tracks with skyline/truncation overlap resolution, quantizes silence gaps into `REST` tokens on a half-beat grid, filters pitches to MIDI `48–84` (37 pitches + 1 `REST` = 38 tokens), and splits by source MIDI file (80% train / 10% val / 10% test) before creating 50-token sliding windows.
- **Custom LSTM Model**: `Input(50) -> Embedding(64) -> LSTM(128) -> Dense(38, softmax)` trained with Adam, Sparse Categorical Crossentropy, EarlyStopping, and best-checkpoint saving.
- **Autoregressive Generation & Temperature Sampling**: Temperature-scaled sampling (`0.5–1.5`) with probability validation, reproducible random seeds, and `pretty_midi` MIDI export.
- **Flask API & Web UI**: Single-load model serving, `/api/health`, `/api/generate`, `/api/download/<filename>`, and a responsive dark-mode UI with Tone.js playback.

## Architecture

```text
Nottingham MIDI Dataset
  -> preprocessing/dataset_manager.py (download, verify, extract)
  -> preprocessing/midi_parser.py     (monophonic melody extraction)
  -> preprocessing/sequence_encoder.py (pitch/REST tokenization + sliding windows)
  -> preprocessing/prepare_dataset.py (file-level 80/10/10 split + .npz export)
  -> model/architecture.py            (Embedding + LSTM + Softmax)
  -> model/train.py                   (training, EarlyStopping, plots)
  -> model/evaluate.py                (test metrics + generation quality)
  -> generation/sampler.py            (validated temperature sampling)
  -> generation/music_generator.py    (autoregressive sequence generation)
  -> generation/midi_exporter.py      (note events + verified MIDI export)
  -> backend/app.py & routes.py       (Flask API)
  -> frontend/                        (HTML5/CSS3/JS + Tone.js playback)
```

## Technology Stack

- **Language**: Python 3.11+
- **ML / Data**: TensorFlow / Keras, NumPy, Matplotlib
- **MIDI**: `pretty_midi`
- **Backend**: Flask
- **Frontend**: HTML5, CSS3, Vanilla JavaScript, Tone.js
- **Testing**: `pytest`

## Dataset Attribution

- **Nottingham MIDI Dataset**: [https://github.com/jukedeck/nottingham-dataset](https://github.com/jukedeck/nottingham-dataset)

## Setup & Installation

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify environment and create directories
python -m scripts.check_environment
```

## Operational Workflow

### 1. Prepare Dataset

Automatically downloads, verifies, extracts, and preprocesses the Nottingham MIDI Dataset:

```bash
python -m preprocessing.prepare_dataset
```

Optional flags:
- `--dataset-dir <path>`: Use a manually supplied local MIDI directory.
- `--inspect-only`: Print dataset statistics without writing processed files.

### 2. Train the LSTM Model

```bash
python -m model.train
```

Optional flags: `--epochs`, `--batch-size`, `--patience`.

Saves:
- `artifacts/music_model.keras`
- `artifacts/model_config.json`
- `artifacts/training_history.json`
- `artifacts/training_loss.png`
- `artifacts/training_accuracy.png`

### 3. Evaluate the Model

```bash
python -m model.evaluate
```

Computes validation/test loss and accuracy, prediction distribution (`artifacts/evaluation_metrics.png`), and sample generation diversity metrics.

### 4. Generate a Melody (CLI)

```bash
python -m generation.music_generator --num-notes 100 --temperature 0.8 --tempo 100 --seed 42
```

### 5. Start the Web Application

```bash
python -m backend.app
```

Open `http://127.0.0.1:5000` in your browser.

## API Documentation

- `GET /api/health`: Returns `{ "status", "model_loaded", "model_config_loaded", "model_config" }`.
- `POST /api/generate`: Accepts `{ "num_notes": 100, "temperature": 0.8, "tempo": 100, "random_seed": 42 }` (`random_seed` optional). Limits: `num_notes` `50–300`, `temperature` `0.5–1.5`, `tempo` `60–160`. Returns `filename`, `download_url`, metadata, and `note_events`.
- `GET /api/download/<filename>`: Safely downloads a generated `.mid` file from `outputs/`.

## Testing

```bash
python -m pytest -v
```

## Limitations & Future Enhancements

- **Limitations**: Monophonic pitch + `REST` tokens only; fixed half-beat rhythmic grid (expressive note durations and polyphony are not modeled).
- **Future Enhancements**: Duration/velocity tokens, polyphonic chord accompaniment, key/tempo conditioning, and multi-layer or Transformer architectures.
