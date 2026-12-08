"""Transcript normalisation and the CTC vocabulary.

The checkpoint uses an uppercase character vocabulary with `|` as the word
delimiter, while the dataset transcripts are lowercase. The vocabulary is
taken from the checkpoint tokenizer so the existing CTC head still lines up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

ALLOWED_CHARACTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ' ")
APOSTROPHES = {"\u2018": "'", "\u2019": "'", "\u02bc": "'"}


def normalize_transcript(text: str) -> str:
    """Uppercase, unify apostrophes, and drop unsupported characters.

    The Indian subset only has `a-z`, space and `'`, so nothing is lost on
    this data.
    """
    if text is None:
        raise ValueError("transcript is None")
    normalized = "".join(APOSTROPHES.get(char, char) for char in str(text))
    normalized = normalized.upper()
    cleaned = "".join(
        char if char in ALLOWED_CHARACTERS else " " for char in normalized
    )
    return " ".join(cleaned.split())

@dataclass(frozen=True)
class CTCVocabulary:
    """Character-level CTC vocabulary derived from the checkpoint tokenizer."""

    char_to_id: Mapping[str, int]
    id_to_char: Mapping[int, str]
    blank_id: int
    
    

    @classmethod
    def from_tokenizer(cls, tokenizer) -> "CTCVocabulary":
        vocab = tokenizer.get_vocab()
        blank_id = int(tokenizer.pad_token_id)
        word_delimiter = tokenizer.word_delimiter_token
        if word_delimiter not in vocab:
            raise ValueError("tokenizer has no word delimiter token")
        

        char_to_id: dict[str, int] = {}
        id_to_char: dict[int, str] = {}
        for token, token_id in vocab.items():
            if len(token) != 1:
                continue
            token_id = int(token_id)
            if token == word_delimiter:
                char_to_id[" "] = token_id
                id_to_char[token_id] = " "
            elif token in ALLOWED_CHARACTERS:
                char_to_id[token] = token_id
                id_to_char[token_id] = token

        missing = sorted(ALLOWED_CHARACTERS - set(char_to_id))
        if missing:
            raise ValueError(f"tokenizer vocabulary is missing characters: {missing}")
        if blank_id in id_to_char:
            raise ValueError("blank token collides with a character token")

        
        return cls(
            char_to_id=char_to_id,
            id_to_char=id_to_char,
            blank_id=blank_id,
        )

    def encode(self, text: str) -> list[int]:
        """Encode a transcript to token ids, including the word delimiter."""
        normalized = normalize_transcript(text)
        if not normalized:
            raise ValueError("transcript is empty after normalisation")
        try:
            return [self.char_to_id[char] for char in normalized]
        except KeyError as error:
            raise ValueError(f"unsupported character in transcript: {error}") from error

    def decode_tokens(self, token_ids: list[int]) -> str:
        """Map already-collapsed token ids back to uppercase text."""
        pieces = []
        for token_id in token_ids:
            if token_id not in self.id_to_char:
                raise ValueError(f"token id {token_id} is not in the vocabulary")
            pieces.append(self.id_to_char[token_id])
        return "".join(pieces).strip()