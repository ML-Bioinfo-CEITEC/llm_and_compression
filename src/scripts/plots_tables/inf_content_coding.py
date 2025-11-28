from pathlib import Path

import polars as pl
import pyranges as pr

plots_path = Path("/home/jovyan/diplomka/llm_and_compression/results/figures_plots")
repeats_bed_path = Path("data/repeat_masker.bed")

per_token_path = Path(
    "results/information_content/hg38/128/fixed_N/hg38_bin_per_token.bedgraph"
)

repeats_df = pl.read_csv(repeats_bed_path, has_header=False, separator="\t")
repeats_df.columns = ["Chromosome", "Start", "End", "Feature", "Score", "Strand"]
repeats_df = repeats_df.filter(pl.col("Feature").str.contains("Alu"))

bin_25_path = Path("results/information_content/hg38/128/fixed_N/hg38_bin_25.bedgraph")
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
    pl.col("attributes").str.extract(r'gene_type "([^"]+)"').alias("gene_type"),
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
            "gene_type",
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

mirna_mask = gtf_pr[(gtf_pr.Feature == "gene") & (gtf_pr.gene_type == "miRNA")].merge()
snorna_mask = gtf_pr[
    (gtf_pr.Feature == "gene") & (gtf_pr.gene_type == "snoRNA")
].merge()
lncrna_mask = gtf_pr[
    (gtf_pr.Feature == "gene") & (gtf_pr.gene_type == "lncRNA")
].merge()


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
repeats_pr = pr.PyRanges(repeats_df.to_pandas())


mirna_over = inf_pr.intersect(mirna_mask)
snorna_over = inf_pr.intersect(snorna_mask)
lncrna_over = inf_pr.intersect(lncrna_mask)

mirna_stats = get_overlap_stats(mirna_over)
snorna_stats = get_overlap_stats(snorna_over)
lncrna_stats = get_overlap_stats(lncrna_over)


repeats_over = inf_pr.intersect(repeats_pr)
repeats_stats = get_overlap_stats(repeats_over)


exon_stats = get_overlap_stats(exon_over)
intron_stats = get_overlap_stats(intron_over)
interg_stats = get_overlap_stats(interg_over)


summary = pl.DataFrame(
    {
        "Annotation": [
            "Exon",
            "Intron",
            "Intergenic",
            "Alu Repeats",
            "miRNA",
            "snoRNA",
            "lncRNA",
        ],
        "Mean Information Content": [
            exon_stats["weighted_mean"],
            intron_stats["weighted_mean"],
            interg_stats["weighted_mean"],
            repeats_stats["weighted_mean"],
            mirna_stats["weighted_mean"],
            snorna_stats["weighted_mean"],
            lncrna_stats["weighted_mean"],
        ],
        "Median Information Content": [
            exon_stats["median"],
            intron_stats["median"],
            interg_stats["median"],
            repeats_stats["median"],
            mirna_stats["median"],
            snorna_stats["median"],
            lncrna_stats["median"],
        ],
        "Number of Overlaps": [
            len(exon_over),
            len(intron_over),
            len(interg_over),
            len(repeats_over),
            len(mirna_over),
            len(snorna_over),
            len(lncrna_over),
        ],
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
repeats_df = pl.from_pandas(repeats_over.df)

exon_df = exon_df.with_columns(Annotation=pl.lit("Exon"))

intron_df = intron_df.with_columns(Annotation=pl.lit("Intron"))

interg_df = interg_df.with_columns(Annotation=pl.lit("Intergenic"))
repeats_df = repeats_df.with_columns(Annotation=pl.lit("Alu Repeats"))

mirna_df = pl.from_pandas(mirna_over.df).with_columns(Annotation=pl.lit("miRNA"))
snorna_df = pl.from_pandas(snorna_over.df).with_columns(Annotation=pl.lit("snoRNA"))
lncrna_df = pl.from_pandas(lncrna_over.df).with_columns(Annotation=pl.lit("lncRNA"))


mirna_df_stats = mirna_df["Value"].describe()
mirna_df_stats = mirna_df_stats.with_columns(feature=pl.lit("miRNA")).pivot(
    on="statistic", values="value"
)

snorna_df_stats = snorna_df["Value"].describe()
snorna_df_stats = snorna_df_stats.with_columns(feature=pl.lit("snoRNA")).pivot(
    on="statistic", values="value"
)

lnc_df_stats = lncrna_df["Value"].describe()
lnc_df_stats = lnc_df_stats.with_columns(feature=pl.lit("lncRNA")).pivot(
    on="statistic", values="value"
)


mirna_df_stats = mirna_df["Value"].describe()
mirna_df_stats = mirna_df_stats.with_columns(feature=pl.lit("miRNA")).pivot(
    on="statistic", values="value"
)


exon_df_stats = exon_df["Value"].describe()
exon_df_stats = exon_df_stats.with_columns(feature=pl.lit("Exon")).pivot(
    on="statistic", values="value"
)

intron_df_stats = intron_df["Value"].describe()
intron_df_stats = intron_df_stats.with_columns(feature=pl.lit("Intron")).pivot(
    on="statistic", values="value"
)
interg_df_stats = interg_df["Value"].describe()
interg_df_stats = interg_df_stats.with_columns(feature=pl.lit("Intergenic")).pivot(
    on="statistic", values="value"
)
repeats_df_stats = repeats_df["Value"].describe()
repeats_df_stats = repeats_df_stats.with_columns(feature=pl.lit("Alu Repeats")).pivot(
    on="statistic", values="value"
)

stats_df = pl.concat(
    [exon_df_stats, intron_df_stats, interg_df_stats, repeats_df_stats]
)
stats_df.write_csv("results/information_content/stats.csv")

plot_df = pl.concat([exon_df, intron_df, interg_df, repeats_df])
plot_df = plot_df.sample(fraction=1.0, shuffle=True)
annotation_order = ["Exon", "Intron", "Intergenic", "Alu Repeats"]

TARGET_SAMPLE_SIZE = 5_000_000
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
    + scale_fill_manual(values=["#008080", "#FF7F50", "#1E90FF", "#b339aa"])
    + theme_classic()
)

violin_plot

violin_plot.save(
    plots_path / "hg_38_information_content_region_violin_plt_with_Alu_repeats.png",
    dpi=300,
)


## small RNA violin plot

small_RNA_stats_df = pl.concat([mirna_df_stats, snorna_df_stats, lnc_df_stats])
small_RNA_stats_df.write_csv("results/small_RNA_inf_content_stats.csv")


plot_df = pl.concat([mirna_df, snorna_df, lncrna_df.sample(1000000)])
plot_df = plot_df.sample(fraction=1.0, shuffle=True)
annotation_order = ["miRNA", "snoRNA", "lncRNA"]


violin_plot = (
    ggplot(plot_df, aes(x="Annotation", y="Value", fill="Annotation"))
    + geom_violin(style="full", trim=True, show_legend=False)
    + geom_boxplot(width=0.1, fill="white", show_legend=False)
    + scale_x_discrete(limits=annotation_order)
    + labs(
        title="Distribution of Information Across Non-Coding RNAs",
        x="Genomic Feature",
        y="Information Content (bits)",
    )
    + scale_fill_manual(values=["#DAA520", "#DC143C", "#2E8B57"])
    + theme_classic()
)

violin_plot

## REPEATMASKER

# repeats_pr = pr.PyRanges(repeats_df.to_pandas())


# repeats_over = inf_pr.intersect(repeats_pr)
# repeats_stats = get_overlap_stats(repeats_over)


############# snoRNA ##########

snoRNA_gtf_path = Path("data/hg38_Ensembl_V109_Scottlab_2023_snoRNAs.gtf")

snoRNA_gtf_df = pl.read_csv(
    snoRNA_gtf_path,
    separator="\t",
    has_header=False,
    comment_prefix="#",  # skip header lines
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


snoRNA_gtf_pr = pr.read_gtf(snoRNA_gtf_path)
sno_df = pl.from_pandas(snoRNA_gtf_pr.df)
sno_df["gene_biotype"].unique().to_list()

sno_df_filtered = sno_df.filter(pl.col("gene_biotype") == "snoRNA")
sno_pr = pr.PyRanges(sno_df_filtered.to_pandas())
exon_union = sno_pr[sno_pr.Feature == "exon"].merge()
