import re
from pathlib import Path

import polars as pl


def write_stats(stats_df: pl.DataFrame, output_path: Path):
    if output_path.exists():
        with open(output_path, "a") as file:
            stats_df.write_csv(file, include_header=False)
    else:
        with open(output_path, "w") as file:
            stats_df.write_csv(file, include_header=True)


def read_fasta(fasta_path: Path) -> tuple[str, str]:
    print("-> Reading the fasta file")
    header = []
    dna = []
    with open(fasta_path, "r") as in_file:
        for line in in_file:
            line = line.strip()
            if line.startswith(">"):
                header.append(line)
            else:
                dna.append(re.sub("[^ACTG]", "", line.upper()))
    dna_seq = "".join(dna)
    return dna_seq, header[0]
