"""Write each Indian-accent clip to a WAV file and build the manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from bharatasr.data.audio import check_wav_bytes
from bharatasr.data.config import load_config
from bharatasr.data.hub import download_shards, sql_list


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    accent = config["dataset"]["accent"].upper()
    sample_rate = config["audio"]["sample_rate"]
    audio_dir = Path(config["paths"]["audio_dir"])
    audio_dir.mkdir(parents=True, exist_ok=True)

    files = download_shards(config)
    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")

    rows = []
    for split, paths in files.items():
        cursor = con.execute(
            f"""
            SELECT id, speaker, transcription, audio.bytes
            FROM read_parquet({sql_list(paths)})
            WHERE upper(accent) = ?
            """,
            [accent],
        )
        while batch := cursor.fetchmany(256):
            for row_id, speaker, text, payload in batch:
                duration = check_wav_bytes(payload, sample_rate)
                (audio_dir / f"{row_id}.wav").write_bytes(payload)
                rows.append(
                    {
                        "id": row_id,
                        "speaker": speaker,
                        "transcription": text,
                        "duration": duration,
                        "split": split,
                    }
                )
        print(f"{split}: {sum(r['split'] == split for r in rows)} clips")

    manifest = pd.DataFrame(rows)
    if manifest["id"].duplicated().any():
        raise ValueError("duplicate utterance ids in the manifest")
    manifest_path = Path(config["paths"]["manifest_path"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(manifest_path, index=False)

    print(f"\n{len(manifest)} clips, {manifest['duration'].sum() / 3600:.2f} hours")
    print(f"WAV files: {audio_dir}")
    print(f"Manifest:  {manifest_path}")


if __name__ == "__main__":
    main()