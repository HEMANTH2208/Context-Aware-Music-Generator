"""Unit tests for the PyTorch Decoder-Only Music Transformer and training/generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from model.transformer_architecture import DecoderOnlyMusicTransformer, TransformerConfig
from model.transformer_train import train_transformer
from tokenization.remi_tokenizer import REMITokenizer


def test_transformer_forward_and_autoregressive_generate() -> None:
    tok = REMITokenizer()
    cfg = TransformerConfig(
        vocab_size=tok.vocab_size,
        embed_dim=64,
        num_layers=2,
        num_heads=4,
        ff_dim=128,
        context_length=64,
        pad_id=tok.pad_id,
    )
    model = DecoderOnlyMusicTransformer(cfg)

    x = torch.randint(0, tok.vocab_size, (2, 16), dtype=torch.long)
    logits = model(x)
    assert logits.shape == (2, 16, tok.vocab_size)

    prompt = tok.encode_tokens(["BOS", "GENERATION_MODE_NORMAL", "GENRE_FOLK", "GENERATE_NEW_COMPOSITION"])
    out1 = model.generate(prompt, max_new_tokens=20, temperature=0.8, eos_id=tok.eos_id, pad_id=tok.pad_id, seed=42)
    out2 = model.generate(prompt, max_new_tokens=20, temperature=0.8, eos_id=tok.eos_id, pad_id=tok.pad_id, seed=42)
    assert 1 <= len(out1) <= 20
    assert out1 == out2
    assert tok.pad_id not in out1


def test_transformer_train_save_and_reload(tmp_path: Path) -> None:
    tok = REMITokenizer()
    tok_path = tmp_path / "remi_tokenizer.json"
    tok.save(tok_path)

    rng = np.random.default_rng(7)
    seq_len = 32
    train_arr = rng.integers(1, tok.vocab_size, size=(16, seq_len), dtype=np.int64)
    val_arr = rng.integers(1, tok.vocab_size, size=(8, seq_len), dtype=np.int64)

    train_npz = tmp_path / "remi_train.npz"
    val_npz = tmp_path / "remi_val.npz"
    np.savez_compressed(train_npz, sequences=train_arr)
    np.savez_compressed(val_npz, sequences=val_arr)

    model_path = tmp_path / "decoder_transformer.pt"
    cfg_path = tmp_path / "transformer_config.json"
    hist_path = tmp_path / "transformer_history.json"
    plot_path = tmp_path / "loss.png"

    history = train_transformer(
        train_path=train_npz,
        val_path=val_npz,
        tokenizer_path=tok_path,
        model_path=model_path,
        config_path=cfg_path,
        history_path=hist_path,
        loss_plot_path=plot_path,
        epochs=2,
        batch_size=8,
    )
    assert len(history["train_loss"]) == 2
    assert model_path.exists()
    assert cfg_path.exists()
    assert plot_path.exists()

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    reloaded = DecoderOnlyMusicTransformer(TransformerConfig(**ckpt["config"]))
    reloaded.load_state_dict(ckpt["model_state_dict"])
    reloaded.eval()
    out = reloaded.generate([tok.bos_id], max_new_tokens=10, seed=1)
    assert len(out) >= 1
