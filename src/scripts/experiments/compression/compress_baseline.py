import datetime as dt
from pathlib import Path

import polars as pl
import torch

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.probability_models.BaselineProbabilityModel import (
    BaselineProbabilityModel,
)
from llm_and_compression.utils.hub import get_tokenizer
from llm_and_compression.utils.io import write_stats
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)
from .compression_statistics import get_stats


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")


def compress_baseline(
    dna_seq: str,
    output_table_path: str | Path | None,
    run_name: str | None,
    tokenizer_repo_name: str = "vojtam/DNAGPT2_128",
):
    tokenizer = get_tokenizer(tokenizer_repo_name)
    prob_model = BaselineProbabilityModel(tokenizer)

    uncompressed_len = prob_model.compute_token_distributions(dna_seq)
    coder = Coder(prob_model, state_bits=64, reset_model_after_finish=True)

    compressed = coder.encode()
    decompressed = coder.decode(compressed, uncompressed_len)
    decompressed = [int(tok_id) for tok_id in decompressed]
    decompressed_seq = tokenizer.decode(decompressed)

    assert dna_seq == decompressed_seq
    comp_percentage = compression_percentage(len(compressed), dna_seq)
    bpb = bits_per_base(len(compressed), len(dna_seq))

    stats = get_stats(len(compressed), dna_seq, compute_complexity=True)
    complexity = stats["complexity"]
    entropy = stats["entropy"]

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "timestamp": dt.datetime.now(),
            "method": "Baseline-Unigram",
            "tokenizer": tokenizer_repo_name,
            "len_raw": len(dna_seq),
            "n_tokens": uncompressed_len,
            "seq_complexity": complexity,
            "seq_entropy": entropy,
            "bpb": bpb,
            "compression_percentage": comp_percentage,
        }
    )
    if output_table_path:
        print(f"-> writing encoding statistics into {output_table_path}")
        write_stats(run_df, Path(output_table_path))
    print(run_df)
    return run_df
