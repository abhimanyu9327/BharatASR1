"""Download dataset shards from the Hugging Face Hub."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download


def download_shards(config: dict) -> dict[str, list[Path]]:
    """Download the shards listed in the config; return local paths per split."""
    dataset = config["dataset"]
    files = {}
    for split, shard_names in dataset["shards"].items():
        files[split] = [
            Path(
                hf_hub_download(
                    repo_id=dataset["id"],
                    filename=name,
                    repo_type="dataset",
                    revision=dataset["revision"],
                    local_dir=config["paths"]["raw_dir"],
                )
            )
            for name in shard_names
        ]
    return files


def sql_list(paths: list[Path | str]) -> str:
    """['a.parquet', 'b.parquet'] -> "['a.parquet', 'b.parquet']" for DuckDB."""
    return "[" + ", ".join(f"'{p}'" for p in paths) + "]"