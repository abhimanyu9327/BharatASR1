"""Greedy CTC decoding: best token per frame, merge repeats, drop blanks."""

from __future__ import annotations

import torch

from bharatasr.text import CTCVocabulary


def collapse(token_ids: list[int], blank_id: int) -> list[int]:
    """Merge consecutive repeats, then remove blanks."""
    result = []
    previous = None
    for token_id in token_ids:
        if token_id != previous and token_id != blank_id:
            result.append(token_id)
        previous = token_id
    return result


def greedy_decode(
    logits: torch.Tensor, frame_lengths: torch.Tensor, vocabulary: CTCVocabulary
) -> list[str]:
    """(batch, frames, vocab) logits -> one string per clip, ignoring padded frames."""
    best = logits.argmax(dim=-1)
    return [
        vocabulary.decode_tokens(collapse(best[i, :n].tolist(), vocabulary.blank_id))
        for i, n in enumerate(frame_lengths.tolist())
    ]