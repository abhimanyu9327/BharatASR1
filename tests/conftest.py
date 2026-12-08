"""Shared test fixtures."""

from __future__ import annotations

import pytest

from bharatasr.text import CTCVocabulary

CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ'"


def make_vocabulary() -> CTCVocabulary:
    char_to_id = {character: index + 5 for index, character in enumerate(CHARACTERS)}
    char_to_id[" "] = 4
    id_to_char = {token_id: character for character, token_id in char_to_id.items()}
    return CTCVocabulary(
        char_to_id=char_to_id,
        id_to_char=id_to_char,
        blank_id=0,
    )


@pytest.fixture()
def vocabulary() -> CTCVocabulary:
    return make_vocabulary()