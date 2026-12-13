"""API tests for Flask health, generation, download, and error handling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.app import create_app
from config import VOCAB_SIZE
from generation.music_generator import MusicGenerator
from model.architecture import build_lstm_model
from preprocessing.sequence_encoder import create_note_mapping, save_note_mapping


def _build_test_generator(tmp_path: Path) -> MusicGenerator:
    seq_len = 8
    model = build_lstm_model(vocab_size=VOCAB_SIZE, sequence_length=seq_len)
    model_path = tmp_path / "music_model.keras"
    model.save(model_path)

    mapping = create_note_mapping()
    mapping_path = tmp_path / "note_mapping.json"
    save_note_mapping(mapping, mapping_path)

    config_path = tmp_path / "model_config.json"
    config_path.write_text(
        json.dumps(
            {
                "vocab_size": VOCAB_SIZE,
                "sequence_length": seq_len,
                "pitch_range": [48, 84],
                "rhythmic_grid": {"beats_per_step": 0.5, "note_duration_ratio": 0.85},
            }
        ),
        encoding="utf-8",
    )

    seed_path = tmp_path / "train.npz"
    x_seed = np.full((4, seq_len), 12, dtype=np.int32)
    y_seed = np.full((4,), 14, dtype=np.int32)
    np.savez_compressed(seed_path, X=x_seed, y=y_seed)

    return MusicGenerator(
        model_path=model_path,
        config_path=config_path,
        mapping_path=mapping_path,
        seed_data_path=seed_path,
    )


def test_health_when_model_unavailable(tmp_path: Path) -> None:
    app = create_app(generator=None, load_model=False, outputs_dir=tmp_path)
    client = app.test_client()

    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["model_loaded"] is False
    assert data["status"] == "degraded"

    gen_res = client.post("/api/generate", json={"num_notes": 100})
    assert gen_res.status_code == 503


def test_generate_and_download_workflow(tmp_path: Path) -> None:
    generator = _build_test_generator(tmp_path)
    outputs_dir = tmp_path / "outputs"
    app = create_app(generator=generator, load_model=False, outputs_dir=outputs_dir)
    client = app.test_client()

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.get_json()["model_loaded"] is True

    # Invalid parameters
    bad_res = client.post("/api/generate", json={"num_notes": 10, "temperature": 0.8})
    assert bad_res.status_code == 400

    bad_temp = client.post("/api/generate", json={"num_notes": 60, "temperature": 5.0})
    assert bad_temp.status_code == 400

    # Valid generation
    gen_res = client.post(
        "/api/generate",
        json={"num_notes": 60, "temperature": 0.8, "tempo": 120, "random_seed": 42},
    )
    assert gen_res.status_code == 200
    payload = gen_res.get_json()
    assert payload["success"] is True
    assert payload["num_notes"] == 60
    assert len(payload["note_events"]) == 60
    assert payload["download_url"].startswith("/api/download/")

    # Download generated file
    dl_res = client.get(payload["download_url"])
    assert dl_res.status_code == 200
    assert len(dl_res.data) > 0

    # Missing file returns 404
    missing_res = client.get("/api/download/does_not_exist.mid")
    assert missing_res.status_code == 404

    # Path traversal blocked
    traversal_res = client.get("/api/download/..%2Fsecret.mid")
    assert traversal_res.status_code == 400
