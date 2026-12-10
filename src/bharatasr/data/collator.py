"""Pad dataset items of different lengths into one batch."""

from __future__ import annotations

import torch
from torch.nn.utils.rnn import pad_sequence


def collate(items: list[dict]) -> dict:
    waveforms = [item["input_values"] for item in items]
    lengths = torch.tensor([len(w) for w in waveforms])
    input_values = pad_sequence(waveforms, batch_first=True)
    attention_mask = (torch.arange(input_values.shape[1]) < lengths[:, None]).long()
    labels = pad_sequence([item["labels"] for item in items], batch_first=True, padding_value=-100)
    return {
        "input_values": input_values,
        "attention_mask": attention_mask,
        "labels": labels,
        "ids": [item["id"] for item in items],
        "texts": [item["text"] for item in items],
    }