from __future__ import annotations

import torch

from bharatasr.decode import collapse, greedy_decode


def test_collapse_merges_repeats_then_drops_blanks():
    assert collapse([7, 7, 0, 7, 9, 9, 0, 0], blank_id=0) == [7, 7, 9]


def test_greedy_decode_ignores_padded_frames(vocabulary):
    h, i = vocabulary.char_to_id["H"], vocabulary.char_to_id["I"]
    path = [h, h, 0, i, i]
    logits = torch.zeros(1, len(path), 32)
    logits[0, torch.arange(len(path)), torch.tensor(path)] = 1.0
    assert greedy_decode(logits, torch.tensor([5]), vocabulary) == ["HI"]
    assert greedy_decode(logits, torch.tensor([2]), vocabulary) == ["H"]