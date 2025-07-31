import datetime as dt
import random

import polars as pl
import torch

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.compress import compress
from llm_and_compression.arithmetic_encoder.GPTProbabilityModel import (
    GPTProbabilityModel,
)
from llm_and_compression.utils.hub import get_hg_dna_dataset, get_model, get_tokenizer
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)
from llm_and_compression.utils.sequence_complexity import seq_complexity, seq_entropy

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint = "LongSafari/hyenadna-medium-160k-seqlen-hf"


def compress_hyena(
    dna_seq: str,
    run_name: str,
    repo_name: str = "LongSafari/hyenadna-medium-160k-seqlen-hf",
):
    tokenizer = get_tokenizer(repo_name, False)
    model = get_model(repo_name, DEVICE, bfloat16=True)

    llm_prob_model = GPTProbabilityModel(model, tokenizer, DEVICE)
    uncompressed_len = llm_prob_model.compute_distributions(
        dna_seq, scale_factor=35000, batch_size=64, max_context_len=2**10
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
            "method": "HyenaDNA",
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


def compress_LLM(
    dna_seq: str,
    run_name: str,
    hf_model_repo: str,
):
    model = get_model(hf_model_repo, DEVICE)
    tokenizer = get_tokenizer(hf_model_repo)
    uncompressed_len = len(tokenizer.encode(dna_seq))

    compressed_bits, llm_prob_model = compress(dna_seq, model, tokenizer, DEVICE)

    comp_percentage = compression_percentage(len(compressed_bits), dna_seq)
    bpb = bits_per_base(len(compressed_bits), len(dna_seq))
    entropy = seq_entropy(dna_seq)
    complexity = seq_complexity(dna_seq)

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "timestamp": dt.datetime.now(),
            "method": "LLM",
            "model": hf_model_repo,
            "len_raw": len(dna_seq),
            "n_tokens": uncompressed_len,
            "seq_complexity": complexity,
            "seq_entropy": entropy,
            "bpb": bpb,
            "compression_percentage": comp_percentage,
        }
    )
    # print(run_df)
    # if output_table_path:
    #     print(f"-> writing encoding statistics into {output_table_path}")
    #     write_stats(run_df, Path(output_table_path))
    return run_df


def main():
    dataset = get_hg_dna_dataset()
    seqs = dataset[random.choices(range(len(dataset)), k=100)]["Seq"]

    results_hyena = map(
        lambda item: compress_hyena(item[1], f"hg38_random_seq_{item[0]}"),
        enumerate(seqs),
    )
    res_hyena = pl.concat(results_hyena, how="align")
    res_hyena.write_csv("../../results/100_random_human_sequences_hyena.csv")
    results_LLM = map(
        lambda item: compress_LLM(
            item[1], f"hg38_random_seq_{item[0]}", "vojtam/DNAGPT2_128"
        ),
        enumerate(seqs),
    )

    res_LLM = pl.concat(results_LLM, how="align")

    res_LLM.write_csv("../../results/100_random_human_sequences_LLM.csv")


if __name__ == "__main__":
    main()
