"""Write tiny smoke-test splits: the same few train clips as both train and val."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bharatasr.data.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--smoke-config", default="configs/smoke_data.yaml")
    parser.add_argument("--clips", type=int, default=8)
    args = parser.parse_args()

    split_dir = Path(load_config(args.config)["paths"]["split_dir"])
    smoke_dir = Path(load_config(args.smoke_config)["paths"]["split_dir"])
    smoke_dir.mkdir(parents=True, exist_ok=True)

    clips = pd.read_parquet(split_dir / "train.parquet").head(args.clips)
    for name in ("train", "val"):
        clips.to_parquet(smoke_dir / f"{name}.parquet", index=False)
    print(f"wrote {len(clips)} clips as train and val to {smoke_dir}")


if __name__ == "__main__":
    main()
    