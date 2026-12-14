"""API tests for Flask health, generation, download, and error handling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.app import create_app
from config import VOCAB_SIZE
from generation.conditional_generator import ConditionalMusicGenerator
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

    # Download generated MP3 file
    assert payload["download_url"].endswith(".mp3")
    dl_res = client.get(payload["download_url"])
    assert dl_res.status_code == 200
    assert dl_res.mimetype == "audio/mpeg"
    assert len(dl_res.data) > 0

    # Missing file returns 404
    missing_res = client.get("/api/download/does_not_exist.mid")
    assert missing_res.status_code == 404

    # Path traversal blocked
    traversal_res = client.get("/api/download/..%2Fsecret.mid")
    assert traversal_res.status_code == 400


def test_composer_endpoints_and_options(tmp_path: Path, monkeypatch) -> None:
    seq_len = 8
    model = build_lstm_model(vocab_size=VOCAB_SIZE, sequence_length=seq_len)
    model_path = tmp_path / "music_model.keras"
    model.save(model_path)

    mapping = create_note_mapping()
    mapping_path = tmp_path / "note_mapping.json"
    save_note_mapping(mapping, mapping_path)

    config_path = tmp_path / "model_config.json"
    config_path.write_text(
        json.dumps({"vocab_size": VOCAB_SIZE, "sequence_length": seq_len}),
        encoding="utf-8",
    )

    seed_path = tmp_path / "train.npz"
    np.savez_compressed(
        seed_path,
        X=np.full((4, seq_len), 12, dtype=np.int32),
        y=np.full((4,), 14, dtype=np.int32),
    )

    monkeypatch.setattr("model.model_registry.MODEL_PATH", model_path)
    monkeypatch.setattr("model.model_registry.MODEL_CONFIG_PATH", config_path)
    monkeypatch.setattr("model.model_registry.CONDITIONAL_MODEL_PATH", tmp_path / "missing_cond.keras")
    monkeypatch.setattr("model.model_registry.CONDITIONAL_MODEL_CONFIG_PATH", tmp_path / "missing_cond.json")

    cond_gen = ConditionalMusicGenerator(
        model_id="baseline_lstm",
        mapping_path=mapping_path,
        seed_data_path=seed_path,
    )
    app = create_app(
        generator=None,
        conditional_generator=cond_gen,
        load_model=False,
        outputs_dir=tmp_path / "outputs",
    )
    client = app.test_client()

    opts_res = client.get("/api/options")
    assert opts_res.status_code == 200
    assert "Folk" in opts_res.get_json()["genres"]

    ready_res = client.get("/api/ready")
    assert ready_res.status_code == 200
    assert ready_res.get_json()["ready"] is True

    comp_res = client.post(
        "/api/compositions",
        json={
            "genre": "Cinematic",
            "mood": "Emotional",
            "energy": "Low",
            "tempo": 80,
            "duration_seconds": 12,
            "instruments": ["Piano", "Strings", "Bass"],
            "random_seed": 11,
        },
    )
    assert comp_res.status_code == 201
    comp = comp_res.get_json()["composition"]
    comp_id = comp["composition_id"]

    regen_mel = client.post(f"/api/compositions/{comp_id}/regenerate-melody", json={})
    assert regen_mel.status_code == 200

    regen_ch = client.post(f"/api/compositions/{comp_id}/regenerate-chords", json={})
    assert regen_ch.status_code == 200

    regen_bass = client.post(f"/api/compositions/{comp_id}/regenerate-bass", json={})
    assert regen_bass.status_code == 200

    patch_res = client.patch(f"/api/compositions/{comp_id}", json={"tempo": 100})
    assert patch_res.status_code == 200
    assert patch_res.get_json()["composition"]["tempo"] == 100

    dl_url = patch_res.get_json()["composition"]["download_url"]
    assert dl_url.endswith(".mp3")
    dl_res = client.get(dl_url)
    assert dl_res.status_code == 200
    assert dl_res.mimetype == "audio/mpeg"
