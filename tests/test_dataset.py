from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from bharatasr.data.dataset import SpeechDataset, normalize_waveform


def test_normalize_waveform_zero_mean_unit_variance():
    audio = np.array([0.1, 0.2, 0.3, 0.6], dtype=np.float32)
    normalized = normalize_waveform(audio)
    assert normalized.dtype == np.float32
    assert normalized.mean() == pytest.approx(0.0, abs=1e-6)
    assert normalized.std() == pytest.approx(1.0, abs=1e-3)


def test_normalize_waveform_silence_stays_finite():
    normalized = normalize_waveform(np.zeros(100, dtype=np.float32))
    assert np.isfinite(normalized).all()


def test_dataset_item(tmp_path, vocabulary):
    sf.write(tmp_path / "utt-1.wav", np.zeros(8000, dtype=np.float32), 16000, subtype="PCM_16")
    frame = pd.DataFrame([{"id": "utt-1", "transcription": "hello world"}])
    item = SpeechDataset(frame, tmp_path, vocabulary)[0]
    assert item["input_values"].shape == (8000,)
    assert item["labels"].tolist() == vocabulary.encode("hello world")
    assert item["id"] == "utt-1"
    assert item["text"] == "hello world"