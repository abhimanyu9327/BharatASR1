from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from bharatasr.data.audio import check_wav_bytes, load_audio


def wav_bytes(sample_rate: int = 16000, seconds: float = 1.0, channels: int = 1) -> bytes:
    audio = np.zeros((int(sample_rate * seconds), channels), dtype=np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_check_returns_duration():
    assert check_wav_bytes(wav_bytes(seconds=2.5)) == pytest.approx(2.5)


def test_check_rejects_wrong_sample_rate():
    with pytest.raises(ValueError, match="expected 16000 Hz"):
        check_wav_bytes(wav_bytes(sample_rate=8000))


def test_check_rejects_stereo():
    with pytest.raises(ValueError, match="mono"):
        check_wav_bytes(wav_bytes(channels=2))


def test_check_rejects_empty_payload():
    with pytest.raises(ValueError, match="empty"):
        check_wav_bytes(b"")


def test_load_audio_roundtrip(tmp_path):
    path = tmp_path / "clip.wav"
    path.write_bytes(wav_bytes(seconds=0.5))
    audio = load_audio(path)
    assert audio.dtype == np.float32
    assert audio.shape == (8000,)