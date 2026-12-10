"""Corpus-level word and character error rates."""

from __future__ import annotations

from bharatasr.text import normalize_transcript


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Fewest substitutions, deletions and insertions turning reference into hypothesis."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[j - 1] + (ref_item != hyp_item),
                    previous[j] + 1,
                    current[j - 1] + 1,
                )
            )
        previous = current
    return previous[-1]


def error_rates(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    """Total edits / total reference units, over the whole corpus."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length")
    word_edits = word_count = char_edits = char_count = 0
    for reference, hypothesis in zip(references, hypotheses):
        ref_words = normalize_transcript(reference).split()
        hyp_words = normalize_transcript(hypothesis).split()
        word_edits += edit_distance(ref_words, hyp_words)
        word_count += len(ref_words)
        ref_chars = list("".join(ref_words))
        hyp_chars = list("".join(hyp_words))
        char_edits += edit_distance(ref_chars, hyp_chars)
        char_count += len(ref_chars)
    if word_count == 0:
        raise ValueError("references contain no words")
    return {"wer": word_edits / word_count, "cer": char_edits / char_count}