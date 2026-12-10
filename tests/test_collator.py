from __future__ import annotations

import torch

from bharatasr.data.collator import collate


def make_item(waveform: list[float], labels: list[int], index: int) -> dict:
    return {
        "input_values": torch.tensor(waveform),
        "labels": torch.tensor(labels),
        "id": f"utt-{index}",
        "text": f"text {index}",
    }


def test_collate_pads_audio_and_labels():
    batch = collate([make_item([0.1, 0.2, 0.3], [5, 6], 0), make_item([0.4, 0.5], [7], 1)])
    assert torch.allclose(batch["input_values"], torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.0]]))
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batch["labels"].tolist() == [[5, 6], [7, -100]]
    assert batch["ids"] == ["utt-0", "utt-1"]
    assert batch["texts"] == ["text 0", "text 1"]