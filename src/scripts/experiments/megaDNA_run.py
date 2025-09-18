import torch

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.megaDNAProbabilityModel import (
    megaDNAProbabilityModel,
)
from llm_and_compression.tokenizers.FixedVocabTokenizer import FixedVocabTokenizer
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)

vocab = {"**": 0, "A": 1, "T": 2, "C": 3, "G": 4, "#": 5}

tokenizer = FixedVocabTokenizer(vocab, 1024)


dna_seq = "ACGTGCTGACGT" * 1500
hf_model_repo = "lingxusb/megaDNA_updated"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = torch.load(
    "/home/jovyan/diplomka/llm_and_compression/results/models/megaDNA_phage_145M.pt",
    map_location=torch.device(DEVICE),
    weights_only=False,
)

llm_prob_model = megaDNAProbabilityModel(model, tokenizer, DEVICE)

uncompressed_len = len(tokenizer.encode(dna_seq))

input_ids = tokenizer.encode(dna_seq)
llm_prob_model.compute_token_distributions(dna_seq, stride=700, max_context_len=8192)

coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

compressed = coder.encode()
decompressed = coder.decode(compressed, uncompressed_len)
decompressed = [int(tok_id) for tok_id in decompressed]
decompressed_seq = tokenizer.decode(decompressed)

assert dna_seq == decompressed_seq
comp_percentage = compression_percentage(len(compressed), dna_seq)
bpb = bits_per_base(len(compressed), len(dna_seq))
bpb
