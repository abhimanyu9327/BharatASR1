"""Check and load mono 16 kHz WAV audio."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000


def check_wav_bytes(payload: bytes, sample_rate: int = SAMPLE_RATE) -> float:
    """Check a WAV payload is mono at `sample_rate`; return its duration in seconds."""
    if not payload:
        raise ValueError("empty audio payload")
    info = sf.info(io.BytesIO(payload))
    if info.samplerate != sample_rate:
        raise ValueError(f"expected {sample_rate} Hz, got {info.samplerate} Hz")
    if info.channels != 1:
        raise ValueError(f"expected mono audio, got {info.channels} channels")
    return info.frames / info.samplerate


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load a mono WAV file as float32 samples in [-1, 1]."""
    audio, rate = sf.read(str(path), dtype="float32")
    if rate != sample_rate:
        raise ValueError(f"{path}: expected {sample_rate} Hz, got {rate} Hz")
    if audio.ndim != 1:
        raise ValueError(f"{path}: expected mono audio, got shape {audio.shape}")
    return audio