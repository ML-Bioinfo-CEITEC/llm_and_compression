from pathlib import Path

import polars as pl

bed_path = Path("results/information_content/hg38/128/fixed_N/hg38_bin_25.bedgraph")

bed_df = pl.read_csv(bed_path, has_header=False, separator="\t")
bed_df.columns = ["chr", "start", "end", "value"]

stats = bed_df.describe()
value_stats = stats.select(["statistic", "value"])
value_stats.to_dicts()

value_stats_dict = {
    stat_dict["statistic"]: stat_dict["value"] for stat_dict in value_stats.to_dicts()
}
