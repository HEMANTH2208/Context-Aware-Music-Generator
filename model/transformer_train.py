"""Training pipeline for the Decoder-Only Music Transformer."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import ARTIFACTS_DIR, ensure_project_directories
from model.transformer_architecture import DecoderOnlyMusicTransformer, TransformerConfig
from tokenization.dataset_builder import (
    REMI_CONTEXT_LENGTH,
    REMI_TOKENIZER_PATH,
    REMI_TRAIN_DATA_PATH,
    REMI_VAL_DATA_PATH,
)
from tokenization.remi_tokenizer import REMITokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

TRANSFORMER_MODEL_PATH: Path = ARTIFACTS_DIR / "decoder_transformer.pt"
TRANSFORMER_CONFIG_PATH: Path = ARTIFACTS_DIR / "transformer_config.json"
TRANSFORMER_HISTORY_PATH: Path = ARTIFACTS_DIR / "transformer_training_history.json"
TRANSFORMER_LOSS_PLOT_PATH: Path = ARTIFACTS_DIR / "transformer_training_loss.png"


def _save_loss_plot(history: dict[str, list[float]], plot_path: Path) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history.get("train_loss", []), label="Train Loss")
    if history.get("val_loss"):
        ax.plot(epochs, history["val_loss"], label="Validation Loss")
    ax.set_title("Decoder-Only Transformer Training & Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def train_transformer(
    train_path: Path = REMI_TRAIN_DATA_PATH,
    val_path: Path = REMI_VAL_DATA_PATH,
    tokenizer_path: Path = REMI_TOKENIZER_PATH,
    model_path: Path = TRANSFORMER_MODEL_PATH,
    config_path: Path = TRANSFORMER_CONFIG_PATH,
    history_path: Path = TRANSFORMER_HISTORY_PATH,
    loss_plot_path: Path = TRANSFORMER_LOSS_PLOT_PATH,
    epochs: int = 8,
    batch_size: int = 16,
    learning_rate: float = 3e-4,
    patience: int = 3,
    max_samples: int | None = None,
) -> dict[str, list[float]]:
    """Train the Decoder-Only Transformer with AdamW, cosine LR schedule, and EarlyStopping."""
    ensure_project_directories()
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            "REMI dataset not found. Run 'python -m tokenization.dataset_builder' first."
        )

    tokenizer = REMITokenizer.load(tokenizer_path)
    with np.load(train_path) as d:
        train_arr = d["sequences"]
    with np.load(val_path) as d:
        val_arr = d["sequences"]

    if max_samples is not None:
        train_arr = train_arr[:max_samples]
        val_arr = val_arr[: max(1, max_samples // 5)]

    seq_len = int(train_arr.shape[1]) if len(train_arr) > 0 else REMI_CONTEXT_LENGTH
    cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=seq_len,
        pad_id=tokenizer.pad_id,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DecoderOnlyMusicTransformer(cfg).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_arr).long()),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(val_arr).long()),
        batch_size=batch_size,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    best_val_loss = float("inf")
    no_improve = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        for (batch,) in train_loader:
            batch = batch.to(device)
            inputs = batch[:, :-1]
            targets = batch[:, 1:]

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_train_loss += float(loss.item())

        scheduler.step()
        avg_train_loss = total_train_loss / max(1, len(train_loader))

        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                inputs = batch[:, :-1]
                targets = batch[:, 1:]
                logits = model(inputs)
                loss = criterion(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
                total_val_loss += float(loss.item())
        avg_val_loss = total_val_loss / max(1, len(val_loader))

        history["train_loss"].append(round(avg_train_loss, 4))
        history["val_loss"].append(round(avg_val_loss, 4))
        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f",
            epoch,
            epochs,
            avg_train_loss,
            avg_val_loss,
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            no_improve = 0
            torch.save(
                {"model_state_dict": model.state_dict(), "config": cfg.to_dict()},
                model_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

    with config_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                **cfg.to_dict(),
                "tokenizer_version": tokenizer.version,
                "dataset": "Nottingham MIDI Dataset (Folk)",
            },
            fh,
            indent=2,
        )

    with history_path.open("w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    _save_loss_plot(history, loss_plot_path)
    logger.info("Saved Decoder-Only Transformer to %s (best_val_loss=%.4f)", model_path, best_val_loss)
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Decoder-Only Music Transformer.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()
    train_transformer(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
    )
