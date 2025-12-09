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

gene_df = gtf_df.filter(pl.col("Feature") == "gene")

gene_pr = pr.PyRanges(
    gene_df.select(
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


joined_pr = inf_pr.join(gene_pr)


joined_df = pl.from_pandas(joined_pr.df)


gene_stats_df = (
    joined_df.with_columns(
        (pl.col("End") - pl.col("Start")).alias("w")  # w = segment length
    )
    .group_by("gene_name")
    .agg(
        [
            pl.col("w").sum().alias("total_length"),
            (pl.col("Value") * pl.col("w")).sum().alias("sum_val_w"),
            ((pl.col("Value") ** 2) * pl.col("w")).sum().alias("sum_val_sq_w"),
            pl.col("Chromosome").first(),
            pl.col("gene_type").first(),
            pl.col("Start").min(),
            pl.col("End").max(),
        ]
    )
    .with_columns(
        (pl.col("sum_val_w") / pl.col("total_length")).alias("mean_inf_content"),
        (pl.col("sum_val_sq_w") / pl.col("total_length")).alias("mean_sq"),
    )
    .with_columns(
        (pl.col("mean_sq") - (pl.col("mean_inf_content") ** 2)).alias("variance")
    )
    .with_columns(pl.col("variance").sqrt().alias("std_inf_content"))
    .select(
        [
            "gene_name",
            "Chromosome",
            "Start",
            "End",
            "gene_type",
            "mean_inf_content",
            "std_inf_content",
        ]
    )
    .sort("mean_inf_content", descending=True)
)

gene_stats_df.write_csv(
    "results/information_content/genes_information_content_stats.csv"
)

exon_union = gtf_pr[gtf_pr.Feature == "exon"].merge()
gene_union = gtf_pr[gtf_pr.Feature == "gene"].merge()
intron_region = gene_union.subtract(exon_union)

exons_df = pl.from_pandas(gtf_pr.join(exon_union).df).select(
    ["gene_name", "Chromosome", "Start_b", "End_b"]
)
exons_df.columns = ["gene_name", "chromosome", "start", "end"]
introns_df = pl.from_pandas(gtf_pr.join(intron_region).df).select(
    ["gene_name", "Chromosome", "Start_b", "End_b"]
)
introns_df.columns = ["gene_name", "chromosome", "start", "end"]

exons_df.write_csv("results/information_content/genes_exons.csv")
introns_df.write_csv("results/information_content/genes_introns.csv")


## Get 1000 random genes
genes_sample = gene_stats_df.sample(1000).select(
    ["gene_name", "mean_inf_content", "std_inf_content"]
)
genes_sample.columns = ["gene_name", "mean", "std"]

genes_sample.write_csv("results/information_content/genes_stats_1000_sample.csv")
