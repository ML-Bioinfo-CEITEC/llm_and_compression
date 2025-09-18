from pathlib import Path

import polars as pl
from plotnine import (
    aes,
    annotate,
    element_text,
    geom_col,
    geom_vline,
    ggplot,
    labs,
    scale_x_discrete,
    theme,
    theme_seaborn,
)

per_token_path = Path("results/information_content/fixed_N/hg38_bin_per_token.bedgraph")

token_inf_df = pl.read_csv(per_token_path, has_header=False, separator="\t")
token_inf_df.columns = ["chr", "start", "end", "value"]

bins = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15]

hist_df = (
    token_inf_df.with_columns(pl.col("value").cut(bins).alias("bin"))
    .group_by("bin")
    .len()
    .sort("bin")
)

print(hist_df)

df_save_path = Path("results/information_content/fixed_N/per_token_bins.csv")
hist_df.write_csv(df_save_path)
hist_df = pl.read_csv(df_save_path)

cols = hist_df.columns

median_value = token_inf_df["value"].median()

inf_content_histogram = (
    ggplot(hist_df)
    + geom_col(
        aes(x="bin", y="len"),
        fill="DarkGoldenRod",
        color="black",
        alpha=0.8,
    )
    + scale_x_discrete(limits=hist_df["bin"].to_list())
    + theme_seaborn()
    + geom_vline(
        xintercept=median_value,
        linetype="dashed",
        size=1.2,
        color="#0b3db8",
    )
    + annotate(
        "text",
        x=median_value - 1.5,
        y=225000000,
        label="Median",
        color="#0b3db8",
        size=12,
        ha="left",
    )
    + theme(axis_text_x=element_text(size=9))
    + labs(
        title="Histogram of per-token information content of hg38",
        x="Bin",
        y="Number of tokens",
    )
)

inf_content_histogram

plots_path = Path("results/figures_plots")

inf_content_histogram.save(plots_path / "hg38_inf_content_hist_plt.png", dpi=300)
