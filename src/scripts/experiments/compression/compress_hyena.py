import datetime as dt
from .compression_statistics import get_stats
from pathlib import Path

import polars as pl
import torch

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.probability_models.HyenaProbabilityModel import (
    HyenaProbabilityModel,
)
from llm_and_compression.utils.hub import get_model, get_tokenizer
from llm_and_compression.utils.io import write_stats
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")


def compress_hyena(
    dna_seq: str,
    output_table_path: str | Path | None,
    run_name: str | None,
    repo_name: str = "LongSafari/hyenadna-medium-160k-seqlen-hf",
):
    tokenizer = get_tokenizer(repo_name, True)
    model = get_model(repo_name, DEVICE, bfloat16=True)

    llm_prob_model = HyenaProbabilityModel(model, tokenizer, DEVICE)
    started = dt.datetime.now()
    uncompressed_len = llm_prob_model.compute_token_distributions(
        dna_seq, stride=2**16, max_context_len=2**17
    )

    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)
    compressed_bits = coder.encode()
    finished = dt.datetime.now()
    # decompressed = coder.decode(compressed_bits, uncompressed_len)
    # decompressed = [int(tok_id) for tok_id in decompressed]
    # decompressed_seq = tokenizer.decode(decompressed)

    # assert dna_seq == decompressed_seq
    comp_percentage = compression_percentage(len(compressed_bits), dna_seq)
    bpb = bits_per_base(len(compressed_bits), len(dna_seq))

    stats = get_stats(len(compressed_bits), dna_seq, compute_complexity=True)
    complexity = stats["complexity"]
    entropy = stats["entropy"]

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "started": started,
            "finished": finished,
            "method": "hyenaDNA",
            "model": repo_name,
            "len_raw": len(dna_seq),
            "n_tokens": uncompressed_len,
            "n_bits": len(compressed_bits),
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
