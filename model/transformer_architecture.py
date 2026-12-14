"""PyTorch Decoder-Only Transformer for autoregressive REMI music generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TransformerConfig:
    """Centralized configuration for the Decoder-Only Music Transformer."""

    vocab_size: int
    embed_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    ff_dim: int = 1024
    context_length: int = 512
    dropout: float = 0.1
    pad_id: int = 0
    model_version: str = "decoder_transformer_v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CausalTransformerBlock(nn.Module):
    """Pre-norm decoder-only Transformer block with causal self-attention and FFN."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        norm_x = self.ln1(x)
        attn_out, _ = self.attn(
            norm_x,
            norm_x,
            norm_x,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.ln2(x))
        return x


class DecoderOnlyMusicTransformer(nn.Module):
    """Autoregressive Decoder-Only Transformer for symbolic REMI event generation."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(
            config.vocab_size, config.embed_dim, padding_idx=config.pad_id
        )
        self.pos_emb = nn.Embedding(config.context_length, config.embed_dim)
        self.emb_drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(
                    embed_dim=config.embed_dim,
                    num_heads=config.num_heads,
                    ff_dim=config.ff_dim,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(config.embed_dim)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute next-token logits of shape (batch, seq_len, vocab_size)."""
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            input_ids = input_ids[:, -self.config.context_length :]
            seq_len = self.config.context_length

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.emb_drop(self.token_emb(input_ids) + self.pos_emb(positions))

        # Causal upper-triangular boolean mask: True blocks attention to future tokens
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_ids.device),
            diagonal=1,
        )
        key_padding_mask = input_ids.eq(self.config.pad_id)

        for block in self.blocks:
            x = block(x, causal_mask=causal_mask, key_padding_mask=key_padding_mask)

        x = self.ln_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 256,
        temperature: float = 0.85,
        top_k: int = 32,
        eos_id: int | None = None,
        pad_id: int = 0,
        seed: int | None = None,
    ) -> list[int]:
        """Autoregressively sample new REMI tokens conditioned on prompt_ids."""
        self.eval()
        device = next(self.parameters()).device
        generator = torch.Generator(device=device)
        if seed is not None:
            generator.manual_seed(int(seed))

        tokens = list(prompt_ids)
        generated: list[int] = []
        temp = max(0.1, float(temperature))

        for _ in range(max_new_tokens):
            ctx = tokens[-self.config.context_length :]
            inp = torch.tensor([ctx], dtype=torch.long, device=device)
            logits = self.forward(inp)[0, -1, :] / temp

            # Mask PAD from being sampled
            logits[pad_id] = float("-inf")

            if top_k > 0 and top_k < logits.numel():
                top_vals, _ = torch.topk(logits, top_k)
                logits[logits < top_vals[-1]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            if not torch.isfinite(probs).all() or probs.sum() <= 0:
                break

            next_id = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
            tokens.append(next_id)
            generated.append(next_id)
            if eos_id is not None and next_id == eos_id:
                break

        return generated
