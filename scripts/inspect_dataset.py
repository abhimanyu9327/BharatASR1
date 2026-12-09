"""Explore the Indian-accent subset: counts, speakers and one audio sample."""

from __future__ import annotations

import argparse
import io

import duckdb
import soundfile as sf
from bharatasr.data.hub import download_shards, sql_list

from bharatasr.data.config import load_config

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    accent = config["dataset"]["accent"].upper()
    files = download_shards(config)
    con = duckdb.connect()

    speakers = {}
    characters = set()
    for split, paths in files.items():
        source = f"read_parquet({sql_list(paths)})"

        # 1. rows and speakers per accent (audio column never touched -> fast)
        print(f"\n=== {split} ===")
        print(con.sql(f"""
            SELECT upper(accent) AS accent,
                   count(*) AS samples,
                   count(DISTINCT speaker) AS speakers
            FROM {source}
            GROUP BY 1 ORDER BY samples DESC
        """))

        # 2. decode one Indian clip
        row_id, text, payload = con.execute(f"""
            SELECT id, transcription, audio.bytes
            FROM {source} WHERE upper(accent) = ? LIMIT 1
        """, [accent]).fetchone()
        audio, sr = sf.read(io.BytesIO(payload), dtype="float32")
        print(f"example {row_id}: '{text}'")
        print(f"  sample_rate={sr} shape={audio.shape} seconds={len(audio) / sr:.2f}")

        # 3. remember this split's Indian speakers
        rows = con.execute(f"""
            SELECT DISTINCT speaker FROM {source} WHERE upper(accent) = ?
        """, [accent]).fetchall()
        speakers[split] = {r[0] for r in rows}

        # 4. every character used in Indian transcripts
        texts = con.execute(f"""
            SELECT transcription FROM {source} WHERE upper(accent) = ?
        """, [accent]).fetchall()
        for (text,) in texts:
            characters.update(text)

    # 5. speaker overlap between splits
    print("\n=== Indian speaker overlap ===")
    print("train & valid:", len(speakers["train"] & speakers["valid"]))
    print("train & test :", len(speakers["train"] & speakers["test"]))
    print("valid & test :", len(speakers["valid"] & speakers["test"]))

    print("\n=== characters in Indian transcripts ===")
    print(sorted(characters))



if __name__ == "__main__":
    main()