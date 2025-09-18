from pathlib import Path

import polars as pl
import pyranges as pr

plots_path = Path("/home/jovyan/diplomka/llm_and_compression/results/figures_plots")

per_token_path = Path("results/information_content/fixed_N/hg38_bin_per_token.bedgraph")

bin_25_path = Path("results/information_content/fixed_N/hg38_bin_25.bedgraph")
token_inf_df = pl.read_csv(bin_25_path, has_header=False, separator="\t")
token_inf_df.columns = ["Chromosome", "Start", "End", "Value"]
token_inf_df = token_inf_df.with_columns(
    pl.col("Chromosome").cast(pl.Utf8),
    pl.col("Start").cast(pl.Int64),
    pl.col("End").cast(pl.Int64),
    pl.col("Value").cast(pl.Float64),
)


inf_pr = pr.PyRanges(token_inf_df.to_pandas())


gtf_path = Path("data/gencode.v38.annotation.gtf")

gtf_df = pl.read_csv(
    gtf_path,
    separator="\t",
    has_header=False,
    comment_prefix="#",  # skip header lines
    new_columns=[
        "seqname",
        "source",
        "feature",
        "start",
        "end",
        "score",
        "strand",
        "frame",
        "attributes",
    ],
)

gtf_df = gtf_df.with_columns(
    pl.col("seqname").alias("Chromosome"),
    (pl.col("start") - 1).alias("Start"),  # 1-based -> 0-based
    pl.col("end").alias("End"),
    pl.col("feature").alias("Feature"),
    pl.col("strand").alias("Strand"),
)


# (Optional) pull IDs/names
gtf_df = gtf_df.with_columns(
    pl.col("attributes").str.extract(r'gene_id "([^"]+)"').alias("gene_id"),
    pl.col("attributes").str.extract(r'transcript_id "([^"]+)"').alias("transcript_id"),
    pl.col("attributes").str.extract(r'gene_name "([^"]+)"').alias("gene_name"),
)

gtf_pr = pr.PyRanges(
    gtf_df.select(
        [
            "Chromosome",
            "Start",
            "End",
            "Strand",
            "Feature",
            "gene_id",
            "transcript_id",
            "gene_name",
        ]
    ).to_pandas()
)


chrom_spans = (
    token_inf_df.group_by("Chromosome")
    .agg(pl.col("End").max().alias("chrom_end"))
    .with_columns(pl.lit(0).alias("Start"), pl.col("chrom_end").alias("End"))
    .select(["Chromosome", "Start", "End"])
    .to_pandas()
)
chrom_pr = pr.PyRanges(chrom_spans)

exon_union = gtf_pr[gtf_pr.Feature == "exon"].merge()
gene_union = gtf_pr[gtf_pr.Feature == "gene"].merge()
intron_region = gene_union.subtract(exon_union)
intergenic_region = chrom_pr.subtract(gene_union)


def get_overlap_stats(pr_overlap: pr.PyRanges):
    if len(pr_overlap) == 0:
        return {"weighted_mean": float("nan"), "median": float("nan")}

    df = pr_overlap.df
    L = (df["End"] - df["Start"]).to_numpy()
    v = df["Value"].to_numpy()

    weighted_mean = float((v * L).sum() / L.sum())

    median = df["Value"].median()

    return {"weighted_mean": weighted_mean, "median": median}


exon_over = inf_pr.intersect(exon_union)
intron_over = inf_pr.intersect(intron_region)
interg_over = inf_pr.intersect(intergenic_region)

exon_stats = get_overlap_stats(exon_over)
intron_stats = get_overlap_stats(intron_over)
interg_stats = get_overlap_stats(interg_over)


summary = pl.DataFrame(
    {
        "Annotation": ["Exon", "Intron", "Intergenic"],
        "Weighted Mean Info Content": [
            exon_stats["weighted_mean"],
            intron_stats["weighted_mean"],
            interg_stats["weighted_mean"],
        ],
        "Median Info Content": [
            exon_stats["median"],
            intron_stats["median"],
            interg_stats["median"],
        ],
        "Number of Overlaps": [len(exon_over), len(intron_over), len(interg_over)],
    }
)

print(summary)


from plotnine import (
    aes,
    geom_boxplot,
    geom_violin,
    ggplot,
    labs,
    scale_fill_manual,
    scale_x_discrete,
    theme_classic,
)

exon_df = pl.from_pandas(exon_over.df)
intron_df = pl.from_pandas(intron_over.df)
interg_df = pl.from_pandas(interg_over.df)

exon_df = exon_df.with_columns(Annotation=pl.lit("Exon"))

intron_df = intron_df.with_columns(Annotation=pl.lit("Intron"))

interg_df = interg_df.with_columns(Annotation=pl.lit("Intergenic"))


plot_df = pl.concat([exon_df, intron_df, interg_df])
annotation_order = ["Exon", "Intron", "Intergenic"]

TARGET_SAMPLE_SIZE = 5_000_000
# Calculate the sampling fraction
total_rows = len(plot_df)
sampling_fraction = min(1.0, TARGET_SAMPLE_SIZE / total_rows)

print(f"Original size: {total_rows:,} rows. Sampling fraction: {sampling_fraction:.4f}")


sampled_df_pl = plot_df.filter(
    pl.arange(0, pl.len()).shuffle().over("Annotation")
    < (pl.len().over("Annotation") * sampling_fraction)
)

print(f"Sampled size: {len(sampled_df_pl):,} rows.")


violin_plot = (
    ggplot(sampled_df_pl, aes(x="Annotation", y="Value", fill="Annotation"))
    + geom_violin(style="full", trim=True, show_legend=False)
    + geom_boxplot(width=0.1, fill="white", show_legend=False)
    + scale_x_discrete(limits=annotation_order)
    + labs(
        title="Distribution of Information Content Across Genomic Features",
        x="Genomic Feature",
        y="Information Content (bits)",
    )
    + scale_fill_manual(values=["#008080", "#FF7F50", "#1E90FF"])
    + theme_classic()
)

violin_plot

violin_plot.save(
    plots_path / "hg_38_information_content_region_violin_plt.png", dpi=300
)
