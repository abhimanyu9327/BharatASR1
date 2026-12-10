from __future__ import annotations

import pandas as pd
import pytest

from bharatasr.data.splits import check_speaker_disjoint, speaker_disjoint_split


def make_frame(n_speakers: int = 40, per_speaker: int = 10) -> pd.DataFrame:
    rows = [
        {"id": f"S{s:02d}-{u:02d}", "speaker": f"S{s:02d}"}
        for s in range(n_speakers)
        for u in range(per_speaker)
    ]
    return pd.DataFrame(rows)


def test_split_is_speaker_disjoint_and_complete():
    frame = make_frame()
    train, val = speaker_disjoint_split(frame, 0.2, seed=42)
    assert set(train["speaker"]).isdisjoint(val["speaker"])
    assert sorted(train["id"].tolist() + val["id"].tolist()) == sorted(frame["id"])


def test_split_hits_val_fraction():
    train, val = speaker_disjoint_split(make_frame(), 0.2, seed=42)
    assert len(val) == 80


def test_same_seed_same_split_different_seed_different_split():
    frame = make_frame()
    val_42 = set(speaker_disjoint_split(frame, 0.2, seed=42)[1]["speaker"])
    assert val_42 == set(speaker_disjoint_split(frame, 0.2, seed=42)[1]["speaker"])
    assert val_42 != set(speaker_disjoint_split(frame, 0.2, seed=7)[1]["speaker"])


@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_rejects_bad_fraction(fraction):
    with pytest.raises(ValueError, match="val_fraction"):
        speaker_disjoint_split(make_frame(), fraction)


def test_rejects_single_speaker():
    with pytest.raises(ValueError, match="two speakers"):
        speaker_disjoint_split(make_frame(n_speakers=1))


def test_check_catches_shared_speaker():
    frame = make_frame(n_speakers=3)
    splits = {"train": frame[frame["speaker"] != "S02"], "test": frame[frame["speaker"] != "S00"]}
    with pytest.raises(ValueError, match="train and test share"):
        check_speaker_disjoint(splits)