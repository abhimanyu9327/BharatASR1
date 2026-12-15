"""White Gaussian noise at a target signal-to-noise ratio."""

from __future__ import annotations

import zlib

import numpy as np


def add_white_noise(audio: np.ndarray, snr_db: float, seed: int, sample_id: str) -> np.ndarray:
    """Add noise whose power is `snr_db` below the clip's power, seeded per clip."""
    noise_power = np.mean(audio**2) / 10 ** (snr_db / 10)
    rng = np.random.default_rng([seed, zlib.crc32(sample_id.encode())])
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape)
    return (audio + noise).astype(np.float32)