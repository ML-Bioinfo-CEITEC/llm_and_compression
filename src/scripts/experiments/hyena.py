import datetime as dt
import random
from pathlib import Path

import polars as pl
import torch
from plotnine import *
from tqdm import tqdm

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.compress import compress
from llm_and_compression.arithmetic_encoder.HyenaProbabilityModel import (
    HyenaProbabilityModel,
)
from llm_and_compression.utils.hub import get_hg_dna_dataset, get_model, get_tokenizer
from llm_and_compression.utils.io import read_fasta
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)
from llm_and_compression.utils.sequence_complexity import seq_complexity, seq_entropy

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint = "LongSafari/hyenadna-medium-160k-seqlen-hf"
dna_seq, _ = read_fasta("data/chm13/chr21.fasta")
dna_seq = dna_seq[100000:200000]
# checkpoint = "LongSafari/hyenadna-large-1m-seqlen-hf"
# dna_seq = "".join(random.choices(["ACG", "CGAAGA", "AAAGTGA", "AAACGA"], k=100))

repo_name = checkpoint
tokenizer = get_tokenizer(repo_name, True)
model = get_model(repo_name, DEVICE, bfloat16=True)

llm_prob_model = HyenaProbabilityModel(model, tokenizer, DEVICE)
llm_prob_model._tokenize(dna_seq)
cdfs = llm_prob_model.precompute_cdfs_chunked(
    scale_factor=32768, stride=16000, max_context_len=20000
)
uncompressed_len = len(cdfs)
coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

compressed = coder.encode()
decompressed = coder.decode(compressed, uncompressed_len)
decompressed = [int(tok_id) for tok_id in decompressed]
decompressed_seq = tokenizer.decode(decompressed)

assert dna_seq == decompressed_seq
comp_percentage = compression_percentage(len(compressed), dna_seq)
bpb = bits_per_base(len(compressed), len(dna_seq))
bpb

# #################
from llm_and_compression.arithmetic_encoder.HyenaProbabilityModel import (
    HyenaProbabilityModel,
)

dna_seq, _ = read_fasta("data/chm13/chr21.fasta")
dna_seq = dna_seq[100000:200000]
repo_name = checkpoint
tokenizer = get_tokenizer(repo_name, True)
model = get_model(repo_name, DEVICE, bfloat16=True)

llm_prob_model = HyenaProbabilityModel(model, tokenizer, DEVICE)

uncompressed_len = llm_prob_model.precompute_cdfs_chunked_v2(
    dna_seq, scale_factor=32768, stride=16000, max_context_len=20000
)
coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

compressed = coder.encode()
decompressed = coder.decode(compressed, uncompressed_len)
decompressed = [int(tok_id) for tok_id in decompressed]
decompressed_seq = tokenizer.decode(decompressed)

assert dna_seq == decompressed_seq
comp_percentage = compression_percentage(len(compressed), dna_seq)
bpb = bits_per_base(len(compressed), len(dna_seq))
bpb


# llm_prob_model = HyenaProbabilityModel(model, tokenizer, DEVICE)
# uncompressed_len = llm_prob_model.compute_token_distributions(
#     dna_seq, batch_size=32, max_context_len=5024
# )

# coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

# compressed = coder.encode()

# comp_percentage = compression_percentage(len(compressed), dna_seq)
# bpb = bits_per_base(len(compressed), len(dna_seq))
# bpb


def compress_hyena(
    dna_seq: str,
    run_name: str,
    stride: int,
    max_context_len: int,
    model,
    tokenizer,
    decompress: bool = False,
    repo_name: str = "LongSafari/hyenadna-medium-160k-seqlen-hf",
):
    llm_prob_model = HyenaProbabilityModel(model, tokenizer, DEVICE)
    uncompressed_len = llm_prob_model.compute_token_distributions_fast(
        dna_seq, stride=stride, max_context_len=max_context_len
    )

    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

    compressed = coder.encode()
    if decompress:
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
            "stride": stride,
            "context_len": max_context_len,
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


def sample_sequences(fasta_path: str | Path, n_seqs=20):
    dna_seq, header = read_fasta(Path(fasta_path), keep_N=False)
    lengths = [5000, 10000, 20000, 50000, 150000]

    sequences_dict = dict()
    for length in lengths:
        seqs_length = []
        print(length)
        while len(seqs_length) != n_seqs:
            i = random.randint(0, len(dna_seq) - 1)
            if i + length < len(dna_seq):
                seqs_length.append(dna_seq[i : i + length])

        sequences_dict[length] = seqs_length
    return sequences_dict


def context_sweep(
    repo_name: str = "LongSafari/hyenadna-medium-160k-seqlen-hf",
):
    tokenizer = get_tokenizer(repo_name, True)
    model = get_model(repo_name, DEVICE, bfloat16=True)
    dataset = get_hg_dna_dataset()

    random.seed(123)
    dataset = sample_sequences("../../../data/hg38/chr12.fa.gz", 20)
    seqs = [seq for seq_bin in dataset.values() for seq in seq_bin]

    context_lens = [2**power for power in range(8, 17)]

    all_results = []
    for context_len in context_lens:
        strides = set(
            [64, 128] + [int(context_len / modifier) for modifier in [2, 4, (4 / 3)]]
        )
        per_setting = []
        for stride in strides:
            print(f"{stride=} | {context_len=}")
            for i, seq in enumerate(tqdm(seqs, desc=f"L={context_len}, S={stride}")):
                df = compress_hyena(
                    seq,
                    f"hg38_random_seq_{i}",
                    stride,
                    context_len,
                    model,
                    tokenizer,
                )
                per_setting.append(df)
            config_res_df = pl.concat(per_setting, how="align")
            all_results.append(config_res_df)
    res_df: pl.DataFrame = pl.concat(all_results, how="align")
    res_df.write_csv("../../../results/experiments/hyena_param_sweep.csv")
    # res_df.write_csv("results/experiments/hyena_param_sweep.csv")


# sweep_df = pl.read_csv("results/experiments/hyena_param_sweep.csv")
# sweep_df = sweep_df.filter(pl.col("context_len") < 160000)

# grouped_df = (
#     sweep_df.group_by(["stride", "context_len"])
#     .agg(pl.col("bpb").mean())
#     .sort(pl.col("bpb"))
# )

# grouped_df.write_csv("results/experiments/hyena_param_sweep_eval.csv")

# (
#     ggplot(grouped_df, aes("bpb", "context_len", color="stride"))
#     + geom_point()
#     + geom_smooth(method="lm", color="blue")
# )


def main():
    # dataset = get_hg_dna_dataset()
    # seqs = dataset[random.choices(range(len(dataset)), k=100)]["Seq"]

    # results_hyena = map(
    #     lambda item: compress_hyena(item[1], f"hg38_random_seq_{item[0]}"),
    #     enumerate(seqs),
    # )
    # res_hyena = pl.concat(results_hyena, how="align")
    # res_hyena.write_csv("../../results/100_random_human_sequences_hyena.csv")
    # results_LLM = map(
    #     lambda item: compress_LLM(
    #         item[1], f"hg38_random_seq_{item[0]}", "vojtam/DNAGPT2_128"
    #     ),
    #     enumerate(seqs),
    # )

    # res_LLM = pl.concat(results_LLM, how="align")

    # res_LLM.write_csv("../../results/100_random_human_sequences_LLM.csv")
    context_sweep()


if __name__ == "__main__":
    main()
