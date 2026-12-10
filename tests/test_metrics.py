from __future__ import annotations

import pytest

from bharatasr.metrics import edit_distance, error_rates


def test_edit_distance():
    assert edit_distance(list("kitten"), list("sitting")) == 3
    assert edit_distance([], list("abc")) == 3
    assert edit_distance(list("abc"), []) == 3


def test_error_rates_are_corpus_level():
    rates = error_rates(["the cat sat", "hello world"], ["the dog sat", "hello word"])
    assert rates["wer"] == pytest.approx(2 / 5)
    assert rates["cer"] == pytest.approx(4 / 19)


def test_error_rates_normalise_text():
    assert error_rates(["Hello, World!"], ["HELLO WORLD"]) == {"wer": 0.0, "cer": 0.0}


def test_error_rates_reject_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        error_rates(["a"], [])