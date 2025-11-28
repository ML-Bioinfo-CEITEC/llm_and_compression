from pathlib import Path

import polars as pl
import torch

from llm_and_compression.utils.hub import get_tokenizer
from llm_and_compression.utils.io import read_fasta
from llm_and_compression.utils.metrics import (
    bytes_per_token,
)

device = "cuda" if torch.cuda.is_available() else "cpu"


def run_pipeline(
    sequence: str,
    vocab_size: int,
):
    """Runs the entire pipeline for a given vocabulary size and saves the results."""
    print(f"vocab_size: {vocab_size}")
    tokenizer = get_tokenizer(f"vojtam/DNAGPT2_{vocab_size}")
    # model = get_model(f"vojtam/DNAGPT2_{vocab_size}", device)

    avg_token_len = bytes_per_token(tokenizer, sequence)
    return pl.DataFrame(
        {"vocab_size": vocab_size, "avg_bytes_per_token": avg_token_len}
    )


sizes = [2**exponent for exponent in range(4, 14, 1)]  # 16 up to 8192

chr_20_path = Path("data/chm13/chr20.fasta")

chr20_seq, _ = read_fasta(chr_20_path)
dfs = []
for size in sizes:
    res_df = run_pipeline(chr20_seq, size)
    dfs.append(res_df)

result_df = pl.concat(dfs)
result_df.write_csv("results/tokenizer_avg_token_len_chm13_chr20.csv")
