# Context-Aware AI Music Composer

A full-stack, modular AI-powered music composition studio built with TensorFlow/Keras (Baseline & Conditional LSTMs), `pretty_midi`, `music21`, `librosa`, Flask, Vanilla JavaScript, and Tone.js.

## Overview

The application supports two generation modes:
- **Mode A: Context-Based Composition (Default)** — Translates high-level musical preferences (genre, mood, situation, energy, tempo, duration, instruments, complexity) and optional reference music into a synchronized multi-track MIDI arrangement (**Melody**, **Chords**, **Bass**, and optional **Percussion**) with interactive track editing and piano-roll visualization.
- **Mode B: Classic Melody Generator (Preserved)** — Generates monophonic pitch/`REST` sequences using the baseline LSTM with temperature sampling, note preview, Tone.js playback, and MIDI export.

## Architecture

```text
Nottingham MIDI Dataset (Folk)
  -> preprocessing/dataset_manager.py   (download, verify, extract)
  -> preprocessing/midi_parser.py       (monophonic melody extraction)
  -> preprocessing/sequence_encoder.py  (pitch/REST tokenization + sliding windows)
  -> preprocessing/prepare_dataset.py   (file-level 80/10/10 split + .npz export)

Models & Registry
  -> model/architecture.py              (Baseline LSTM: Embedding(64) -> LSTM(128) -> Softmax(38))
  -> model/conditional_architecture.py  (Conditional LSTM: Note + Genre/Mood/Chord/Energy/Tempo)
  -> model/train.py                     (Baseline training + EarlyStopping + plots)
  -> model/conditional_train.py         (Conditional training with honest Folk fallback)
  -> model/model_registry.py            (Versioned model discovery and loading)

Context, Harmony, Reference & Composition
  -> context/context_mapper.py          (Context-to-music parameter mapping + limitations)
  -> context/condition_encoder.py       (Numerical conditioning vectors)
  -> harmony/chord_generator.py         (Rule-based chord progressions via music21/music theory)
  -> harmony/harmony_validator.py       (Chord-conditioned probability biasing & snapping)
  -> reference/midi_analyzer.py         (MIDI feature extraction via pretty_midi + music21)
  -> reference/audio_analyzer.py        (MP3/WAV feature extraction via librosa)
  -> reference/reference_processor.py   (Safe temp upload handling & context blending)
  -> generation/conditional_generator.py & bass_generator.py
  -> composition/instrument_manager.py, midi_composer.py, composition_manager.py

Web Application
  -> backend/app.py & routes.py         (Flask API)
  -> frontend/                          (Light-theme studio UI, Piano Roll, Tone.js multi-track)
```

## Technology Stack

- **Language**: Python 3.11+
- **ML / Data**: TensorFlow / Keras, NumPy, Matplotlib
- **MIDI & Music Theory**: `pretty_midi`, `music21`
- **Audio Analysis**: `librosa`, `soundfile`
- **Backend**: Flask
- **Frontend**: HTML5, CSS3 (Light Theme), Vanilla JavaScript, Tone.js
- **Testing**: `pytest`

## Setup & Installation

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
python -m scripts.check_environment
```

## Dataset, Preprocessing & Training

1. **Prepare Dataset** (preserves existing `dataset/raw/nottingham/`):
   ```bash
   python -m preprocessing.prepare_dataset
   ```
2. **Train Baseline LSTM** (`artifacts/music_model.keras`):
   ```bash
   python -m model.train
   ```
3. **Train Conditional LSTM** (`artifacts/conditional_music_model.keras`, does not overwrite baseline):
   ```bash
   python -m model.conditional_train --epochs 5 --max-samples 60000
   ```
4. **Evaluate Baseline Model**:
   ```bash
   python -m model.evaluate
   ```

## Running the Application

```bash
python -m backend.app
```

Open `http://127.0.0.1:5000` in your browser.

## API Documentation

- `GET /api/health` — Backend health, active model ID, and configuration status.
- `GET /api/options` — Supported genres, moods, situations, bounds, and registered models.
- `POST /api/reference/analyze` — Optional multipart file upload (`.mid`, `.midi`, `.mp3`, `.wav`, max 15 MB) returning extracted musical features.
- `POST /api/compositions` — Create a multi-track composition from context + optional reference features.
- `GET /api/compositions/<id>` — Retrieve composition state.
- `POST /api/compositions/<id>/regenerate-melody` — Regenerate melody while preserving chords & bass.
- `POST /api/compositions/<id>/regenerate-chords` — Regenerate chords & bass while aligning melody.
- `POST /api/compositions/<id>/variation` — Create a new variation with the same context.
- `PATCH /api/compositions/<id>` — Update tempo, instruments, or energy.
- `POST /api/generate` — Preserved Mode B baseline monophonic melody endpoint.
- `GET /api/download/<filename>` — Path-traversal-safe MIDI download from `outputs/`.

## Testing

```bash
python -m pytest -v
```

## Known Limitations

- **Dataset Scope**: The Nottingham MIDI Dataset is predominantly folk music. Non-Folk genres and mood/situation controls are shaped via transparent rule-based harmony, tempo, pitch range, density, and instrumentation rather than learned multi-genre labels.
- **Audio Reference Analysis**: MP3/WAV analysis via `librosa` extracts approximate tempo, RMS energy, onset density, and chroma key profile; it does not transcribe individual notes or instruments.
- **Rhythmic Grid**: Melody generation uses a fixed half-beat (eighth-note) rhythmic grid.
