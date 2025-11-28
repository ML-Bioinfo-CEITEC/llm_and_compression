import datetime as dt

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.utils.hub import get_model, get_tokenizer
from llm_and_compression.utils.io import read_fasta
from llm_and_compression.utils.metrics import bits_per_base

"""
USAGE:
uv run compress_fasta.py ../../data/human_chr20.fasta ../../results/human.csv --run_name chr20 --method LLM --hf_model_repo vojtam/DNAGPT2_128

"""

DEVICE = "cuda"

hf_model_repo = "vojtam/DNAGPT2_128"


model = get_model(hf_model_repo, DEVICE)
tokenizer = get_tokenizer(hf_model_repo)
dna_seq, _ = read_fasta("data/chm13/chr21.fasta")
dna_seq = dna_seq[:200000]
# dna_seq += "ACGT" * 100000
# dna_seq = "ACGT" * 1000000


from llm_and_compression.arithmetic_encoder.GPTProbabilityModel import (
    GPTProbabilityModel,
)

llm_prob_model = GPTProbabilityModel(model, tokenizer, DEVICE)
# kv = llm_prob_model.compute_token_distributions_windowed("ACGTACGTTT")

uncompressed_len = llm_prob_model.compute_token_distributions_stride(
    dna_seq, stride=256
)
coder = Coder(llm_prob_model)
bits = coder.encode()

decoded_ids = coder.decode(bits, uncompressed_len)
tokenizer.decode(decoded_ids)
bpb = bits_per_base(len(bits), len(dna_seq))
print(bpb)


from llm_and_compression.arithmetic_encoder.GPTProbabilityModel import (
    GPTProbabilityModel,
)

llm_prob_model = GPTProbabilityModel(model, tokenizer, DEVICE)
# kv = llm_prob_model.compute_token_distributions_windowed("ACGTACGTTT")

started = dt.datetime.now()
uncompressed_len = llm_prob_model.compute_token_distributions(dna_seq)
ended = dt.datetime.now()
print(f"elapse: {ended - started}")
coder = Coder(llm_prob_model)
bits = coder.encode()

decoded_ids = coder.decode(bits, uncompressed_len)
tokenizer.decode(decoded_ids)
bpb = bits_per_base(len(bits), len(dna_seq))
print(bpb)


from llm_and_compression.arithmetic_encoder.GPTProbabilityModel import (
    GPTProbabilityModel,
)

llm_prob_model = GPTProbabilityModel(model, tokenizer, DEVICE)
# kv = llm_prob_model.compute_token_distributions_windowed("ACGTACGTTT")

started = dt.datetime.now()
uncompressed_len = llm_prob_model.precompute_cdfs_chunked(dna_seq, 32768, 512, 1024)
ended = dt.datetime.now()
print(f"elapse: {ended - started}")
coder = Coder(llm_prob_model)
bits = coder.encode()

decoded_ids = coder.decode(bits, uncompressed_len)
tokenizer.decode(decoded_ids)
bpb = bits_per_base(len(bits), len(dna_seq))
print(bpb)


from llm_and_compression.arithmetic_encoder.GPTProbabilityModel import (
    GPTProbabilityModel,
)

llm_prob_model = GPTProbabilityModel(model, tokenizer, DEVICE)
# kv = llm_prob_model.compute_token_distributions_windowed("ACGTACGTTT")

coder = Coder(llm_prob_model)
started = dt.datetime.now()
bits = llm_prob_model.encode_chunked(dna_seq, coder)
ended = dt.datetime.now()
print(f"elapse: {ended - started}")

bpb = bits_per_base(len(bits), len(dna_seq))
print(bpb)
