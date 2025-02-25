from pathlib import Path

import polars as pl


def write_stats(stats_df: pl.DataFrame, output_path: Path):
    if output_path.exists():
        with open(output_path, "a") as file:
            stats_df.write_csv(file, include_header=False)
    else:
        with open(output_path, "w") as file:
            stats_df.write_csv(file, include_header=True)
