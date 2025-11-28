from pathlib import Path

import polars as pl

bedgraph_in_path = Path("results/information_content/fixed_N/per_token_unnormed/")
result_dir_path = Path("results/information_content/fixed_N/per_token/")


def normalize_IC_token(bedgraph_path: Path, results_dir_path: Path):
    bed_df = pl.read_csv(
        bedgraph_path,
        separator="\t",
        has_header=False,
        new_columns=["seq", "start", "end", "value"],
    )
    bed_df = bed_df.with_columns(token_width=pl.col("end") - pl.col("start"))

    bed_df = bed_df.with_columns(
        value_normalized=pl.col("value") / pl.col("token_width")
    )
    bed_df = bed_df.select(["seq", "start", "end", "value_normalized"])
    name = bedgraph_path.name
    bed_df.write_csv(result_dir_path / name, include_header=False, separator="\t")


for bed_path in bedgraph_in_path.glob("*.bedgraph"):
    print(bed_path)
    normalize_IC_token(bed_path, result_dir_path)
