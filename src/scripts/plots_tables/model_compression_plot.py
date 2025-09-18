from pathlib import Path

import polars as pl
from plotnine import aes, geom_col, ggplot

plots_path = Path("/home/jovyan/diplomka/llm_and_compression/results/figures_plots")

dnagpt2_df = pl.read_csv("results/experiments/dnagpt2_human.csv")
gzip_df = pl.read_csv("results/experiments/gzip_human.csv")
baseline_df = pl.read_csv("results/experiments/baseline_human.csv").cast(
    {"seq_complexity": pl.Float64, "seq_entropy": pl.Float64}
)
cdgpt_df = pl.read_csv("results/experiments/cdgpt_1k_context_256_stride.csv").cast(
    {"seq_complexity": pl.Float64, "seq_entropy": pl.Float64}
)
hyena_df = pl.read_csv(
    "results/experiments/hyena_human_131k_context_65k_stride.csv"
).cast({"seq_complexity": pl.Float64, "seq_entropy": pl.Float64})
mega_df = pl.read_csv("results/experiments/megaDNA_human.csv")

df = pl.concat(
    [dnagpt2_df, gzip_df, baseline_df, cdgpt_df, hyena_df, mega_df], how="align"
)

df_means = (
    df.select(["name", "method", "bpb"])
    .group_by(pl.col("method"))
    .agg(mean_bpb=pl.col("bpb").mean())
    .sort(pl.col("mean_bpb"))
)

chrom_order = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY", "chrM"]


import matplotlib.patheffects as path_effects
from plotnine import (
    annotate,
    element_blank,
    element_text,
    facet_wrap,
    geom_hline,
    geom_text,
    labs,
    position_dodge,
    scale_fill_manual,
    scale_x_discrete,
    theme,
    theme_classic,
)

shadow_effect = [
    path_effects.Stroke(linewidth=2, foreground="black"),
    path_effects.Normal(),
]
import pandas as pd

methods = ["Baseline-Unigram", "gzip", "CD-GPT", "DNAGPT2", "HyenaDNA", "megaDNA"]
pd_df = df.to_pandas()
chrom_order = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY", "chrM"]
pd_df["name"] = pd.Categorical(df["name"], categories=chrom_order, ordered=True)
pd_df["method"] = pd.Categorical(df["method"], categories=methods, ordered=True)

label_breaks = chrom_order[::2]  # -> ['chr1', 'chr3', 'chr5', ...]

per_chromosome_plt = (
    ggplot(pd_df, aes(x="name", y="bpb", fill="method"))
    + geom_col(stat="identity", position="dodge", show_legend=False)
    + facet_wrap("~method", ncol=2)
    # + scale_x_discrete(breaks=label_breaks)
    + theme_classic()
    + theme(
        axis_text_x=element_text(rotation=70, size=8, hjust=1),
        figure_size=(14, 8),
        strip_text=element_text(weight="bold", size=11),
        strip_background=element_blank(),
    )
    + scale_fill_manual(
        values=["#1B9E77", "#D95F02", "#7570B3", "#E72A8A", "#66A61F", "#E6AB02"]
    )
    + geom_hline(yintercept=2, color="red", linetype="dashed", size=0.9)
    + labs(
        title="Bits per Base Ratio of hg38",
        x="chromosome",
        y="Bits per Base",
        fill="Method",
    )
)

per_chromosome_plt


per_chromosome_plt.save(plots_path / "per_chrom_compression.png", dpi=300)

dodge_text = position_dodge(width=0.9)
model_compression_plt = (
    ggplot(df_means, aes(x="method", y="mean_bpb", fill="method"))
    + geom_col(stat="identity", position="dodge", show_legend=False)
    + geom_hline(yintercept=2, color="red", linetype="dashed", size=1.1)
    # + coord_flip()
    + labs(
        title="Mean Bits per Base Ratio of hg38",
        x="Method",
        y="Mean Bits per Base",
        fill="Method",
    )
    + scale_x_discrete(limits=df_means["method"].to_list())
    + geom_text(
        aes(label="mean_bpb"),
        size=10,
        nudge_y=-0.3,
        va="bottom",
        format_string="{:.2f} bpb",
        family="monospace",
        color="white",
        fontweight="semibold",
        # path_effects=shadow_effect
    )
    + annotate(
        "text",
        x=len(df_means["method"].to_list()) / 2.5,
        y=2.1,
        label=r"Theoretical limit for random DNA ($\log_2(4) = 2.0$ bpb)",
        color="red",
        size=8,
        ha="left",
    )
    # + annotate("rect", xmin=170, xmax=190, ymin=5500, ymax=6000, color="blue", fill=None)
    + scale_fill_manual(
        values=["#1B9E77", "#D95F02", "#7570B3", "#E72A8A", "#66A61F", "#E6AB02"]
    )
    + theme_classic()
    + theme(axis_text_x=element_text(rotation=45, hjust=1), figure_size=(14, 7))
)
model_compression_plt


model_compression_plt.save(plots_path / "hg38_mean_compression_bar_plt.png", dpi=300)
