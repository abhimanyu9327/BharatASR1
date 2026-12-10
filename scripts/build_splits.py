"""Build speaker-disjoint train/val/test splits from the manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bharatasr.data.config import load_config
from bharatasr.data.splits import check_speaker_disjoint, speaker_disjoint_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    manifest = pd.read_parquet(config["paths"]["manifest_path"])
    # the official valid split is not used: all its speakers are also in train (see inspect_dataset.py)
    official = {name: manifest[manifest["split"] == name] for name in ("train", "test")}

    
    train, val = speaker_disjoint_split(
        official["train"], config["split"]["val_fraction"], config["split"]["seed"]
    )
    splits = {"train": train, "val": val, "test": official["test"].reset_index(drop=True)}
    check_speaker_disjoint(splits)

    split_dir = Path(config["paths"]["split_dir"])
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.drop(columns="split").to_parquet(split_dir / f"{name}.parquet", index=False)
        hours = frame["duration"].sum() / 3600
        print(f"{name}: {len(frame)} clips, {frame['speaker'].nunique()} speakers, {hours:.2f} h")
    print(f"Splits: {split_dir}")


if __name__ == "__main__":
    main()