import datetime as dt
import gzip
import re
from pathlib import Path

import fire
import polars as pl
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.LLMProbabilityModel import (
    LLMProbabilityModel,
)
from llm_and_compression.utils.compression_metrics import (
    bits_per_base,
    compression_percentage,
)
from llm_and_compression.utils.sequence_complexity import seq_complexity, seq_entropy

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")


def read_fasta(fasta_path: Path) -> str:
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


def get_model(hf_model_repo: str) -> AutoModelForCausalLM:
    print("-> Getting the model")
    model = AutoModelForCausalLM.from_pretrained(hf_model_repo)
    model.eval()
    model = model.to(DEVICE)
    model = torch.compile(model, mode="max-autotune")
    return model


def get_tokenizer(hf_model_repo: str) -> None:
    tokenizer = AutoTokenizer.from_pretrained(hf_model_repo)

    tokenizer.pad_token = "[PAD]"
    tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids("[PAD]")
    return tokenizer


def write_stats(stats_df: pl.DataFrame, output_path: Path):
    if output_path.exists():
        with open(output_path, "a") as file:
            stats_df.write_csv(file, include_header=False)
    else:
        with open(output_path, "w") as file:
            stats_df.write_csv(file, include_header=True)


def compress_gzip(dna_seq: str, output_table_path: str | Path, run_name: str):
    dna_seq_bytes = dna_seq.encode("ascii")

    print("-> Compressing the sequence")
    compressed = gzip.compress(dna_seq_bytes)  # compressed bytes

    compressed_size_bits = len(compressed) * 8

    print("-> computing statistics")
    comp_percentage = compression_percentage(compressed_size_bits, dna_seq)
    bpb = bits_per_base(compressed_size_bits, len(dna_seq))
    complexity = seq_complexity(dna_seq)
    entropy = seq_entropy(dna_seq)

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "timestamp": dt.datetime.now(),
            "method": "gzip",
            "model": "gzip",
            "len_raw": len(dna_seq),
            "n_tokens": 0,
            "seq_complexity": complexity,
            "seq_entropy": entropy,
            "bpb": bpb,
            "compression_percentage": comp_percentage,
        }
    )
    print(f"-> writing encoding statistics into {output_table_path}")
    write_stats(run_df, Path(output_table_path))


def compress_LLM(
    dna_seq: str,
    output_table_path: str | Path,
    run_name: str,
    hf_model_repo: str,
):
    model = get_model(hf_model_repo)
    tokenizer = get_tokenizer(hf_model_repo)

    llm_prob_model = LLMProbabilityModel(model, tokenizer, DEVICE)
    print("-> tokenizing the sequence and computing the distributions")
    uncompressed_len = llm_prob_model.compute_distributions(dna_seq, 35000, 1024)

    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

    print("-> Encoding the sequence")
    compressed = coder.encode()
    decompressed = coder.decode(compressed, uncompressed_len)

    assert llm_prob_model.input_ids == decompressed
    print("-> computing statistics")
    comp_percentage = compression_percentage(len(compressed), dna_seq)
    bpb = bits_per_base(len(compressed), len(dna_seq))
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

    print(f"-> writing encoding statistics into {output_table_path}")
    write_stats(run_df, Path(output_table_path))


def compress_fasta(
    fasta_path: str,
    output_table_path: str | Path,
    run_name: str | None = None,
    method: str = "LLM",
    use_fasta_header: bool = False,
    hf_model_repo: str | None = None,
) -> None:
    dna_seq, header = read_fasta(Path(fasta_path))
    # dna_seq = dna_seq[:500000]

    if use_fasta_header or run_name is None:
        name = header.replace(" ", "_")
    else:
        name = run_name

    if method == "LLM":
        if not hf_model_repo:
            raise ValueError(
                "no huggingface repo string was supplied. For compression with LLM, HF model is needed"
            )

        compress_LLM(dna_seq, output_table_path, name, hf_model_repo)
    elif method == "gzip":
        compress_gzip(dna_seq, output_table_path, name)


if __name__ == "__main__":
    fire.Fire(compress_fasta)
