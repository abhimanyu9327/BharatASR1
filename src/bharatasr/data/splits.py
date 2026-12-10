"""Speaker-disjoint train/validation split."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def speaker_disjoint_split(
    df: pd.DataFrame, val_fraction: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole speakers as validation, about `val_fraction` of the rows."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    counts = df.groupby("speaker").size()
    if len(counts) < 2:
        raise ValueError("need at least two speakers")
    rng = np.random.default_rng(seed)
    order = counts.index[rng.permutation(len(counts))]
    cumulative = counts[order].cumsum().to_numpy()[:-1]
    n_val = int(np.argmin(np.abs(cumulative - val_fraction * len(df)))) + 1
    is_val = df["speaker"].isin(order[:n_val])
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


def check_speaker_disjoint(splits: dict[str, pd.DataFrame]) -> None:
    """Raise if any two splits share a speaker."""
    for (name_a, a), (name_b, b) in combinations(splits.items(), 2):
        shared = set(a["speaker"]) & set(b["speaker"])
        if shared:
            raise ValueError(
                f"{name_a} and {name_b} share {len(shared)} speakers, e.g. {sorted(shared)[:3]}"
            )