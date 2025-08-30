import datetime as dt

import polars as pl

from llm_and_compression.arithmetic_encoder.BaselineProbabilityModel import (
    BaselineProbabilityModel,
)
from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.utils.hub import get_tokenizer
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)
from llm_and_compression.utils.sequence_complexity import seq_complexity, seq_entropy


def compress_baseline(
    dna_seq: str, run_name: str, tokenizer_repo_name: str = "vojtam/DNAGPT2_128"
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
    complexity = seq_complexity(dna_seq)
    entropy = seq_entropy(dna_seq)

    entropy = seq_entropy(dna_seq)

    complexity = seq_complexity(dna_seq)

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

    return run_df
