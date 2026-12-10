"""PyTorch dataset: one utterance -> normalised waveform and token ids."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from bharatasr.data.audio import load_audio
from bharatasr.text import CTCVocabulary


def normalize_waveform(audio: np.ndarray) -> np.ndarray:
    """Scale to zero mean and unit variance, as Wav2Vec2 expects."""
    return (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)


class SpeechDataset(Dataset):
    """Rows of a split -> model inputs, loaded lazily from WAV files."""

    def __init__(self, frame: pd.DataFrame, audio_dir: str | Path, vocabulary: CTCVocabulary):
        self.frame = frame.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.vocabulary = vocabulary

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict:
        row = self.frame.iloc[index]
        audio = load_audio(self.audio_dir / f"{row['id']}.wav")
        return {
            "input_values": torch.from_numpy(normalize_waveform(audio)),
            "labels": torch.tensor(self.vocabulary.encode(row["transcription"])),
            "id": row["id"],
            "text": row["transcription"],
        }