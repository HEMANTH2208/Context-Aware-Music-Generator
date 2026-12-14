# AI Music Composer — Decoder-Only Transformer Edition

A full-stack, deployment-ready, context-aware AI music composition studio powered by a **PyTorch Decoder-Only Transformer** with **REMI symbolic music tokenization**, **reference-song note conditioning**, **rule-based harmony (`music21`)**, **multi-track MIDI export (`pretty_midi`)**, and **Tone.js** browser playback—preserving the original **TensorFlow/Keras LSTM** models as baseline and fallback.

## Architecture Overview

```text
Nottingham MIDI Dataset (Folk)
  ├── REMI Pipeline (Primary):
  │     tokenization/remi_tokenizer.py  -> Polyphonic REMI + conditioning vocab (215 tokens)
  │     tokenization/dataset_builder.py -> Composition-split train/val + reference/continuation pairs
  │     model/transformer_architecture.py -> PyTorch Decoder-Only Transformer (4L, 4H, d=256, ctx=512)
  │     model/transformer_train.py        -> AdamW, CosineAnnealingLR, grad clipping, EarlyStopping
  └── LSTM Pipeline (Baseline & Fallback):
        model/architecture.py & model/conditional_architecture.py

Context, Reference, Harmony & Composition:
  ├── context/context_mapper.py         -> Genre, mood, situation, energy, complexity -> musical plan
  ├── reference/midi_analyzer.py        -> MIDI note extraction + REMI token conditioning
  ├── reference/audio_transcriber.py    -> MP3/WAV -> Basic Pitch / librosa YIN note transcription
  ├── harmony/chord_generator.py        -> Key-aware major/minor/diminished progressions
  ├── generation/conditional_generator.py -> Transformer (primary) + LSTM fallback generation
  ├── evaluation/novelty_evaluator.py   -> Exact, N-gram & LCS novelty checks
  ├── evaluation/quality_evaluator.py   -> Harmonic compatibility, repetition & density checks
  └── composition/composition_manager.py -> Stateful multi-track editing (Melody, Chords, Bass, Drums)

Web & Deployment:
  ├── backend/app.py & routes.py        -> Flask API + /api/health + /api/ready + Gunicorn
  ├── frontend/                         -> Premium light-theme studio UI, Piano Roll, Tone.js
  └── Dockerfile & gunicorn.conf.py     -> Containerized production deployment
```

## Setup & Installation

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
python -m scripts.check_environment
```

## Training & Model Artifacts

1. **REMI Dataset & Decoder-Only Transformer (Primary)**:
   ```bash
   python -m tokenization.dataset_builder
   python -m model.transformer_train --epochs 6 --batch-size 32
   ```
   Saves `artifacts/decoder_transformer.pt`, `artifacts/transformer_config.json`, `artifacts/remi_tokenizer.json`, and `artifacts/transformer_training_loss.png`.

2. **Baseline & Conditional LSTMs (Fallback / Legacy Mode B)**:
   ```bash
   python -m preprocessing.prepare_dataset
   python -m model.train
   python -m model.conditional_train --epochs 5 --max-samples 60000
   ```

## Running Locally & Production Deployment

- **Local Development**:
  ```bash
  python -m backend.app
  ```
  Open `http://127.0.0.1:5000`.

- **Production (Gunicorn)**:
  ```bash
  gunicorn -c gunicorn.conf.py "backend.app:create_app()"
  ```

- **Docker**:
  ```bash
  docker build -t ai-music-composer .
  docker run -p 8000:8000 --env-file .env.example ai-music-composer
  ```
  Recommended minimum resources for CPU inference: **2 vCPU, 2 GB RAM, 2 GB disk**.

## Environment Variables

See [.env.example](file:///d:/Projects/Music%20Generation/.env.example): `SECRET_KEY`, `FLASK_HOST`, `FLASK_PORT`, `ALLOWED_ORIGINS`, `LOG_LEVEL`, `WEB_CONCURRENCY`, `GUNICORN_THREADS`, `GUNICORN_TIMEOUT`.

## API Endpoints

- `GET /api/health` & `GET /api/ready` — Liveness & readiness probes.
- `GET /api/options` — Supported context options and registered models (`decoder_transformer`, `conditional_lstm`, `baseline_lstm`).
- `POST /api/reference/upload` / `POST /api/reference/analyze` — Optional `.mid`/`.midi`/`.mp3`/`.wav` note extraction & REMI tokenization.
- `POST /api/compositions` — Generate multi-track composition (supports `reference_mode`: `inspired`, `continuation`, `variation`).
- `POST /api/compositions/<id>/regenerate-melody` — Regenerate melody preserving chords & bass.
- `POST /api/compositions/<id>/regenerate-chords` — Regenerate chords & bass aligning melody.
- `POST /api/compositions/<id>/regenerate-bass` — Regenerate bass preserving melody & chords.
- `POST /api/compositions/<id>/variation` — Generate new variation with same context.
- `POST /api/generate` — Preserved Mode B baseline LSTM endpoint.
- `GET /api/download/<filename>` — Path-traversal-safe MIDI download.

## Testing

```bash
python -m pytest -v
```

## Known Limitations

- **Dataset Scope**: The Nottingham MIDI Dataset is predominantly folk music; non-Folk genres and mood labels use transparent rule-based conditioning rather than learned multi-genre labels.
- **Audio Transcription**: MP3/WAV transcription uses Basic Pitch (when installed) or `librosa` onset/YIN estimation; dense polyphonic audio may contain transcription inaccuracies.
- **Novelty Thresholds**: N-gram and LCS novelty checks reduce near-copying from reference or training sequences, but do not constitute legal copyright guarantees.
