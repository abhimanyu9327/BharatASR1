"""Find which dataset shards contain rows for one accent.

Reads only the `accent` column straight from the Hugging Face Hub,
so nothing large is downloaded. Run once; copy the result into
configs/data.yaml.
"""

from __future__ import annotations

import argparse

import duckdb

DATASET = "pengyizhou/accented_english"
REVISION = "4a80d8388f06368a0fa2a325770bec3492cabd3d"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accent", default="INDIAN")
    args = parser.parse_args()

    source = f"hf://datasets/{DATASET}@{REVISION}/data/*.parquet"
    result = duckdb.execute(
        f"""
        SELECT regexp_extract(filename, 'data/[^/]+$') AS shard,
               count(*) AS rows
        FROM read_parquet('{source}', filename=true)
        WHERE upper(accent) = ?
        GROUP BY 1
        ORDER BY 1
        """,
        [args.accent.upper()],
    ).fetchall()

    for shard, rows in result:
        print(f"{shard}  {rows}")
    print(f"total: {sum(rows for _, rows in result)}")


if __name__ == "__main__":
    main()