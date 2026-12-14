from __future__ import annotations

import pytest

from bharatasr.text import (
    CTCVocabulary,
    normalize_transcript,
)

CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ'"


def test_normalize_lowercase_and_whitespace():
    assert normalize_transcript("  hello   world  ") == "HELLO WORLD"


def test_normalize_curly_apostrophe():
    assert normalize_transcript("it\u2019s fine") == "IT'S FINE"


def test_normalize_drops_unsupported_punctuation():
    assert normalize_transcript("well-known, 123!") == "WELL KNOWN"


def test_normalize_rejects_none():
    with pytest.raises(ValueError):
        normalize_transcript(None)




def test_encode_roundtrip(vocabulary):
    text = "the quick brown fox's jump"
    encoded = vocabulary.encode(text)
    assert vocabulary.decode_tokens(encoded) == text.upper()


def test_encode_empty_after_normalisation(vocabulary):
    with pytest.raises(ValueError, match="empty"):
        vocabulary.encode("!!! 123")




class FakeTokenizer:
    def __init__(self, vocab):
        self._vocab = vocab
        self.pad_token_id = 0
        self.word_delimiter_token = "|"
        self.unk_token_id = 3

    def get_vocab(self):
        return self._vocab


def test_vocabulary_from_tokenizer():
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4}
    for index, character in enumerate(CHARACTERS):
        vocab[character] = index + 5
    built = CTCVocabulary.from_tokenizer(FakeTokenizer(vocab))
    assert built.blank_id == 0
    assert built.char_to_id[" "] == 4
    assert built.encode("a b") == [5, 4, 6]


def test_vocabulary_from_tokenizer_rejects_missing_characters():
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "A": 5}
    with pytest.raises(ValueError, match="missing characters"):
        CTCVocabulary.from_tokenizer(FakeTokenizer(vocab))

def test_decode_skips_special_tokens(vocabulary):
    h, i = vocabulary.char_to_id["H"], vocabulary.char_to_id["I"]
    assert vocabulary.decode_tokens([h, 3, i]) == "HI"