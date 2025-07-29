import datetime as dt
from pathlib import Path

import polars as pl
import torch

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.LLMProbabilityModel import (
    LLMProbabilityModel,
)
from llm_and_compression.utils.hub import get_hg_dna_dataset, get_model, get_tokenizer
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)
from llm_and_compression.utils.sequence_complexity import seq_complexity, seq_entropy

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# instantiate pretrained model
checkpoint = "LongSafari/hyenadna-medium-160k-seqlen-hf"
max_length = 160_000


def compress_hyena(
    dna_seq: str,
    output_table_path: str | Path,
    run_name: str,
    repo_name: str = "LongSafari/hyenadna-medium-160k-seqlen-hf",
):
    tokenizer = get_tokenizer(repo_name, False)
    model = get_model(repo_name, DEVICE, bfloat16=True)

    llm_prob_model = LLMProbabilityModel(model, tokenizer, DEVICE)
    uncompressed_len = llm_prob_model.compute_distributions(
        dna_seq, scale_factor=35000, batch_size=64, max_context_len=2**15
    )

    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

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
            "method": "LLM",
            "model": repo_name,
            "len_raw": len(dna_seq),
            "n_tokens": uncompressed_len,
            "seq_complexity": complexity,
            "seq_entropy": entropy,
            "bpb": bpb,
            "compression_percentage": comp_percentage,
        }
    )

    return run_df


dataset = get_hg_dna_dataset()
results = map(lambda seq: compress_hyena(seq, "", "hyenaDNA"), dataset[1:4]["Seq"][:10])
res = pl.concat(results, how="align")
