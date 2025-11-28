from pathlib import Path

import fire
import torch

from llm_and_compression.utils.io import read_fasta
from .compress_DNAGPT2 import compress_GPT_streamed
from .compress_baseline import compress_baseline
from .compress_gzip import compress_gzip
from .compress_hyena import compress_hyena
from .compress_megaDNA import compress_megaDNA
from .compress_cdgpt import compress_cdgpt

"""
USAGE:
uv run compress_fasta.py ../../data/human_chr20.fasta ../../results/human.csv --run_name chr20 --method LLM --hf_model_repo vojtam/DNAGPT2_128

"""


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def compress_fasta(
    fasta_path: str,
    output_table_path: str | None = None,
    run_name: str | None = None,
    method: str = "LLM",
    use_fasta_header: bool = False,
    hf_model_repo: str | None = None,
) -> None:
    dna_seq, header = read_fasta(Path(fasta_path), keep_N=False)

    if (use_fasta_header or run_name is None) and header is not None:
        name = header.replace(" ", "_")
    else:
        name = run_name

    if method == "GPT":
        if not hf_model_repo:
            raise ValueError(
                "no huggingface repo string was supplied. For compression with LLM, HF model is needed"
            )

        compress_GPT_streamed(dna_seq, output_table_path, name, hf_model_repo)
    elif method == "gzip":
        compress_gzip(dna_seq, output_table_path, name)
    elif method == "hyena":
        compress_hyena(dna_seq, output_table_path, name)
    elif method == "megaDNA":
        compress_megaDNA(dna_seq, output_table_path, name)
    elif method == "baseline":
        compress_baseline(dna_seq, output_table_path, name)
    elif method == "cdgpt":
        compress_cdgpt(dna_seq, output_table_path, run_name)


if __name__ == "__main__":
    fire.Fire(compress_fasta)
