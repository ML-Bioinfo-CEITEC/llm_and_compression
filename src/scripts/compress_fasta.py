import re
from pathlib import Path

import fire
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.LLMProbabilityModel import (
    LLMProbabilityModel,
)
from llm_and_compression.utils.compression_metrics import compression_percentage

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_fasta(fasta_path: Path) -> str:
    print("1) Reading the fasta file")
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


def get_model(hf_model_repo: str):
    model = AutoModelForCausalLM.from_pretrained(hf_model_repo)
    model.eval()
    model = model.to(DEVICE)
    return model


def get_tokenizer(hf_model_repo: str):
    tokenizer = AutoTokenizer.from_pretrained(hf_model_repo)

    tokenizer.pad_token = "[PAD]"
    tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids("[PAD]")
    return tokenizer


def compress_fasta(
    fasta_path: str,
    hf_model_repo: str,
    # output_table_path: str | Path,
    # method: str = "LLM",
):
    dna_seq, header = read_fasta(Path(fasta_path))
    dna_seq = dna_seq[:10000]

    model = get_model(hf_model_repo)
    tokenizer = get_tokenizer(hf_model_repo)

    llm_prob_model = LLMProbabilityModel(model, tokenizer, DEVICE)
    uncompressed_len = llm_prob_model.compute_distributions(dna_seq, 35000)

    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)
    print("4) Encoding the sequence")
    compressed = coder.encode()
    decompressed = coder.decode(compressed, uncompressed_len)

    assert llm_prob_model.input_ids == decompressed

    comp_percentage = compression_percentage(compressed, dna_seq)

    print(f"The sequence was compressed by {comp_percentage:.2f}%")


if __name__ == "__main__":
    fire.Fire(compress_fasta)
