from pathlib import Path

import torch
from cdgpt.config import get_config
from cdgpt.model import CDGPT
from cdgpt.tokenizer import SentencePieceTokenizer

from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
config = get_config()

tokenizer_path = Path("results/models/cdgpt/tokenizer.model")
model_path = Path("results/models/cdgpt/CD-GPT-1b.pth")

tokenizer = SentencePieceTokenizer(tokenizer_path.as_posix())
state = torch.load(model_path, map_location=DEVICE)

model = CDGPT(tokenizer.vocab_size, pad_id=tokenizer.pad_id).to(DEVICE)

model.load_state_dict(state["model"], strict=True)

model.eval()

dna_seq = "ACGTCGTAGGATGTGA" * 100
token_ids = tokenizer.encode(dna_seq, bos=False, eos=False)
token_ids = token_ids.unsqueeze(0)
# output = model(token_ids)

from llm_and_compression.arithmetic_encoder.CDGPTProbabilityModel import (
    CDGPTProbabilityModel,
)
from llm_and_compression.arithmetic_encoder.coder import Coder

llm_prob_model = CDGPTProbabilityModel(model, tokenizer, DEVICE)

coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=False)

compressed = llm_prob_model.encode_chunked(
    dna_seq, coder, scale_factor=70000, max_context_len=8, stride=2
)
cdfs = llm_prob_model.cdfs

compressed = coder.encode(static=True)
decompressed = coder.decode(compressed, uncompressed_len, static=True)
print(decompressed)
decompressed = [int(tok_id) for tok_id in decompressed]
decompressed_seq = tokenizer.decode(decompressed)

assert dna_seq == decompressed_seq
comp_percentage = compression_percentage(len(compressed), dna_seq)
bpb = bits_per_base(len(compressed), len(dna_seq))
print(bpb)
