import gzip
import re
from pathlib import Path
from typing import Optional

import polars as pl


def write_stats(stats_df: pl.DataFrame, output_path: Path):
    if output_path.exists():
        with open(output_path, "a") as file:
            stats_df.write_csv(file, include_header=False)
    else:
        with open(output_path, "w") as file:
            stats_df.write_csv(file, include_header=True)


def read_fasta(fasta_path: Path, keep_N: bool = False) -> tuple[str, Optional[str]]:
    print("-> Reading the fasta file")
    header = []
    dna = []

    is_gzipped = str(fasta_path).endswith(".gz")
    _open = gzip.open if is_gzipped else open
    mode = "rt" if is_gzipped else "r"
    with _open(fasta_path, mode) as in_file:
        for line in in_file:
            line = line.strip()
            if line.startswith(">"):
                header.append(line)
            else:
                if keep_N:
                    dna.append(re.sub("[^NACTG]", "", line.upper()))
                else:
                    dna.append(re.sub("[^ACTG]", "", line.upper()))

    dna_seq = "".join(dna)
    if header:
        return dna_seq, header[0]
    return dna_seq, None
