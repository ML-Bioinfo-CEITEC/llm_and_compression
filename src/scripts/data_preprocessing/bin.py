# ### BINNING INF CONTENT

from pathlib import Path

import polars as pl


# slow but readable version
def bin_inf_content_bedgraph(
    chr_to_bin: str,
    bin_size: int,
    inf_bed_graph_dir_path: str | Path = "./results/information_content/per_token",
    chr_sizes_path: str | Path = "./results/information_content/hg38.chrom.sizes",
) -> pl.DataFrame:
    inf_df = pl.read_csv(
        f"{inf_bed_graph_dir_path}/{chr_to_bin}.bedgraph",
        separator="\t",
        has_header=False,
    )
    chr_sizes = pl.read_csv(
        chr_sizes_path,
        separator="\t",
        has_header=False,
    )
    inf_df.columns = ["chr", "start", "end", "value"]
    chr_sizes.columns = ["chr", "value"]

    my_chr_size = chr_sizes.filter(pl.col("chr") == chr_to_bin)["value"].item()
    bin_starts = list(range(0, my_chr_size, bin_size))
    bin_ends = bin_starts[1:] + [my_chr_size]

    bins_df = pl.DataFrame(
        {"start": bin_starts, "end": bin_ends, "chr": chr_to_bin}
    ).with_row_index("bin_id")

    """
    >>> print(overlaps[25:27])
    shape: (2, 9)
    ┌───────┬─────┬──────┬─────────────┬───┬──────────┬───────────────┬─────────────┬─────┐
    │ start ┆ end ┆ chr  ┆ start_right ┆ … ┆ value    ┆ overlap_start ┆ overlap_end ┆ L   │
    │ ---   ┆ --- ┆ ---  ┆ ---         ┆   ┆ ---      ┆ ---           ┆ ---         ┆ --- │
    │ i64   ┆ i64 ┆ str  ┆ i64         ┆   ┆ f64      ┆ i64           ┆ i64         ┆ i64 │
    ╞═══════╪═════╪══════╪═════════════╪═══╪══════════╪═══════════════╪═════════════╪═════╡
    │ 50    ┆ 75  ┆ chrM ┆ 73          ┆ … ┆ 9.050797 ┆ 73            ┆ 75          ┆ 2   │
    │ 75    ┆ 100 ┆ chrM ┆ 73          ┆ … ┆ 9.050797 ┆ 75            ┆ 77          ┆ 2   │
    └───────┴─────┴──────┴─────────────┴───┴──────────┴───────────────┴─────────────┴─────┘
    """

    # the number of rows in cross-join explodes into more than 2^32 rows
    # for even the human chromosome 21
    overlaps = (
        bins_df.join(inf_df, how="cross")
        .filter(
            (pl.col("end") > pl.col("start_right"))
            & (pl.col("end_right") > pl.col("start"))
        )
        .with_columns(
            overlap_start=pl.max_horizontal(pl.col("start"), pl.col("start_right")),
            overlap_end=pl.min_horizontal(pl.col("end"), pl.col("end_right")),
        )
        .with_columns(L=(pl.col("overlap_end") - pl.col("overlap_start")))
    )

    binned = (
        overlaps.group_by("bin_id")
        .agg(
            IC=((pl.col("value") * pl.col("L")).sum() / pl.col("L").sum()),
            span=pl.col("L").sum(),
        )
        .join(bins_df, on="bin_id", how="right")
        .select("chr", "start", "end", "IC")
        .sort("start")
    )
    return binned


def bin_inf_content_bedgraph_fast(
    chr_to_bin: str,
    bin_size: int,
    inf_bed_graph_dir_path: str | Path = "./results/information_content/per_token",
    chr_sizes_path: str | Path = "./results/information_content/hg38.chrom.sizes",
) -> pl.DataFrame:
    inf_df = pl.read_csv(
        f"{inf_bed_graph_dir_path}/{chr_to_bin}.bedgraph",
        separator="\t",
        has_header=False,
    )
    chr_sizes = pl.read_csv(
        chr_sizes_path,
        separator="\t",
        has_header=False,
    )
    inf_df.columns = ["chr", "start", "end", "value"]
    chr_sizes.columns = ["chr", "value"]

    my_chr_size = chr_sizes.filter(pl.col("chr") == chr_to_bin)["value"].item()

    inf = (
        inf_df.lazy()
        .filter(pl.col("chr") == chr_to_bin)
        .with_columns(
            bin_lo=(pl.col("start") // bin_size).cast(pl.Int64),
            bin_hi=((pl.col("end") - 1) // bin_size).cast(pl.Int64),
        )
        .with_columns(bin_idx=pl.int_ranges(pl.col("bin_lo"), pl.col("bin_hi") + 1))
        .explode("bin_idx")
        .with_columns(
            bin_start=(pl.col("bin_idx") * bin_size).cast(pl.Int64),
            bin_end=((pl.col("bin_idx") + 1) * bin_size).cast(pl.Int64),
        )
        .with_columns(
            overlap_start=pl.max_horizontal(pl.col("start"), pl.col("bin_start")),
            overlap_end=pl.min_horizontal(pl.col("end"), pl.col("bin_end")),
        )
        .with_columns(L=(pl.col("overlap_end") - pl.col("overlap_start")))
        .filter(pl.col("L") > 0)
    )

    binned = (
        inf.group_by("bin_idx")
        .agg(
            IC=(pl.col("value") * pl.col("L")).sum() / pl.col("L").sum(),
            span=pl.col("L").sum(),
            start=pl.col("bin_start").first(),
            end=pl.col("bin_end").first(),
        )
        .sort("bin_idx")
        .with_columns(pl.lit(chr_to_bin).alias("chr"))
        .select("chr", "start", "end", "IC")
    ).collect()

    binned[-1, "end"] = my_chr_size
    return binned


def bin_all():
    bins = [25, 250, 2500]
    chroms = ["chr" + str(i) for i in range(1, 23, 1)] + ["chrM", "chrX", "chrY"]

    out_dir = "../../../results/information_content/fixed_N"
    for bin_size in bins:
        print(f"BIN SIZE: {bin_size}")
        for chrom in chroms:
            print(f"CHROM: {chrom}")
            bin_df = bin_inf_content_bedgraph_fast(
                chrom,
                bin_size,
                "../../../results/information_content/fixed_N/per_token",
                "../../../results/information_content/hg38.chrom.sizes",
            )

            bin_dir = out_dir / Path(f"bin_{bin_size}")
            bin_dir.mkdir(exist_ok=True)
            bin_df.write_csv(
                bin_dir / Path(f"{chrom}.bedgraph"),
                include_header=False,
                separator="\t",
            )


if __name__ == "__main__":
    bin_all()
