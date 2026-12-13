"""Temperature-scaled probability sampling for autoregressive token generation."""

from __future__ import annotations

import numpy as np

from config import MAX_TEMPERATURE, MIN_TEMPERATURE


def validate_temperature(
    temperature: float,
    min_temp: float = MIN_TEMPERATURE,
    max_temp: float = MAX_TEMPERATURE,
) -> float:
    """Validate that temperature is a finite number within configured bounds."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError(f"Temperature must be numeric, got {type(temperature).__name__}.")
    temp = float(temperature)
    if not np.isfinite(temp):
        raise ValueError(f"Temperature must be finite, got {temperature}.")
    if temp < min_temp or temp > max_temp:
        raise ValueError(
            f"Temperature {temp} is outside allowed range [{min_temp}, {max_temp}]."
        )
    return temp


def sample_next_token(
    probabilities: np.ndarray,
    temperature: float = 0.8,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample a token index from a model probability distribution using temperature scaling.

    Raises ValueError on invalid, NaN, infinite, negative, or zero-sum distributions.
    """
    temp = validate_temperature(temperature)

    probs = np.asarray(probabilities, dtype=np.float64).ravel()
    if probs.ndim != 1 or probs.size == 0:
        raise ValueError("Probabilities must be a non-empty 1D array.")
    if not np.all(np.isfinite(probs)):
        raise ValueError("Model returned NaN or infinite probabilities.")
    if np.any(probs < 0.0):
        raise ValueError("Model returned negative probability values.")

    total = float(np.sum(probs))
    if total <= 0.0 or not np.isfinite(total):
        raise ValueError("Model returned a zero-sum probability distribution.")

    # Normalize before applying temperature scaling in log space for numerical stability
    probs = probs / total
    clipped = np.clip(probs, 1e-12, 1.0)
    logits = np.log(clipped) / temp
    logits -= np.max(logits)
    exp_logits = np.exp(logits)
    scaled_probs = exp_logits / np.sum(exp_logits)

    if not np.all(np.isfinite(scaled_probs)) or np.sum(scaled_probs) <= 0.0:
        raise ValueError("Temperature-scaled probability distribution is invalid.")

    generator = rng if rng is not None else np.random.default_rng()
    return int(generator.choice(len(scaled_probs), p=scaled_probs))
