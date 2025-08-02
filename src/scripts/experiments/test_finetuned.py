from pathlib import Path

import torch

from llm_and_compression.arithmetic_encoder.compress import compress
from llm_and_compression.utils.hub import get_model, get_tokenizer
from llm_and_compression.utils.io import read_fasta

device = "cuda" if torch.cuda.is_available() else "cpu"


tair1_path = Path("../../data/TAIR/raw/Arabidopsis_thaliana.TAIR10.dna.chromosome.1.fa")

tair1_seq, _ = read_fasta(tair1_path)


def compress_with_model(model_repo_name: str, seq: str, device: str = "cuda"):
    model = get_model(model_repo_name, device)
    tokenizer = get_tokenizer(model_repo_name)
    ae_compression_percent, bpb = compress(seq, model, tokenizer, device, 1024)
    return ae_compression_percent, bpb


ae_compression_percent, bpb = compress_with_model(
    "DNAGPT2_128_finetuned_arabidopsis", tair1_seq, device
)

print(f"Compression percentage finetuned: {ae_compression_percent:.2f}%")
print(f"Bits per base finetuned: {bpb:.4f}")

# ae_compression_percent, bpb = compress_with_model("DNAGPT2_128", tair5_seq, device)

# print(f"Compression percentage base: {ae_compression_percent:.2f}%")
# print(f"Bits per base base: {bpb:.4f}")
