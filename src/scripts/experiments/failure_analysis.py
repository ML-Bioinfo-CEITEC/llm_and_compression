from pathlib import Path

import polars as pl
import pysam

genome_path_dir = Path("data/hg38")

inf_content_25_bin_path = Path(
    "results/information_content/hg38/128/fixed_N/hg38_bin_25.bedgraph"
)

inf_content_df = pl.read_csv(inf_content_25_bin_path, has_header=False, separator="\t")

inf_content_df.columns = ["chr", "start", "end", "value"]

inf_content_df_sorted_desc = inf_content_df.sort(pl.col("value"), descending=True)

top_200_highest = inf_content_df_sorted_desc.head(200)
top_10_lowest = inf_content_df_sorted_desc.tail(10)


def get_seq_and_context(fasta, chrom, start, end, padding=0):
    seq = fasta.fetch(chrom, start, end)
    return seq.upper()


non_n_top10_rows = []
non_n_top10_seqs = []

for row in top_200_highest.iter_rows(named=True):
    chrom = row["chr"]
    fasta = pysam.FastaFile(genome_path_dir / (chrom + ".fa"))
    seq = get_seq_and_context(fasta, chrom, row["start"], row["end"])
    if "N" not in seq and "n" not in seq:
        non_n_top10_rows.append(row)
        non_n_top10_seqs.append(seq)
    if len(non_n_top10_rows) == 10:
        break

non_n_low10_rows = []
non_n_low10_seqs = []

for row in top_10_lowest.iter_rows(named=True):
    chrom = row["chr"]
    fasta = pysam.FastaFile(genome_path_dir / (chrom + ".fa"))
    seq = get_seq_and_context(fasta, chrom, row["start"], row["end"])
    if "N" not in seq and "n" not in seq:
        non_n_low10_rows.append(row)
        non_n_low10_seqs.append(seq)
    if len(non_n_low10_rows) == 10:
        break
