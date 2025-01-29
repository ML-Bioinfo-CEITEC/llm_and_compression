import datetime as dt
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
from llm_and_compression.utils.sequence_complexity import LZcomplexity, seq_complexity

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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
                dna.append(re.sub("[^ACTG]", "", line))
    assert len(header) == 1, "there should be only one header per file"
    dna_seq = "".join(dna)
    return dna_seq, header[0]


def get_model(hf_model_repo: str) -> AutoModelForCausalLM:
    print("-> Getting the model")
    model = AutoModelForCausalLM.from_pretrained(hf_model_repo)
    model.eval()
    model = model.to(DEVICE)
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


def compress_fasta(
    fasta_path: str,
    hf_model_repo: str,
    output_table_path: str | Path,
    run_name: str,
    method: str = "LLM",
    use_fasta_header: bool = False,
) -> None:
    dna_seq, header = read_fasta(Path(fasta_path))
    dna_seq = dna_seq

    if method == "LLM":
        model = get_model(hf_model_repo)
        tokenizer = get_tokenizer(hf_model_repo)

        llm_prob_model = LLMProbabilityModel(model, tokenizer, DEVICE)
        print("-> tokenizing the sequence and computing the distributions")
        uncompressed_len = llm_prob_model.compute_distributions(dna_seq, 35000)

        coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

        print("-> Encoding the sequence")
        compressed = coder.encode()
        decompressed = coder.decode(compressed, uncompressed_len)

        assert llm_prob_model.input_ids == decompressed
        print("-> computing statistics")
        comp_percentage = compression_percentage(compressed, dna_seq)
        bpb = bits_per_base(len(compressed), len(dna_seq))

        complexity = seq_complexity(dna_seq)
        LZ_comp = LZcomplexity(dna_seq)

        run_df = pl.DataFrame(
            {
                "name": run_name
                if run_name is not None and not use_fasta_header
                else header.replace(" ", "_"),
                "timestamp": dt.datetime.now(),
                "method": method,
                "model": hf_model_repo if method == "LLM" else method,
                "len_raw": len(dna_seq),
                "n_tokens": uncompressed_len,
                "seq_complexity": complexity,
                "LZ_complexity": LZ_comp,
                "bpb": bpb,
                "compression_percentage": comp_percentage,
            }
        )

        print(f"-> writing encoding statistics into {output_table_path}")
        write_stats(run_df, Path(output_table_path))


if __name__ == "__main__":
    fire.Fire(compress_fasta)
