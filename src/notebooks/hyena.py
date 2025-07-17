import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.LLMProbabilityModel import (
    LLMProbabilityModel,
)
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
# instantiate pretrained model
checkpoint = "LongSafari/hyenadna-medium-160k-seqlen-hf"
max_length = 160_000

# bfloat16 for better speed and reduced memory usage
tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)

sequence = "GATTACAGATTACAGATTACAGATTACAACCAAAGGAGAGAGTGACCGAGATGATAAACCGGTTTGAGTTTGGATTGAAAGAGAGACCTTGAGAGAGATTATAAC"
tokens = tokenizer(sequence, return_tensors="pt")
input_ids = tokens["input_ids"].to("cuda")

with torch.no_grad():
    outputs = model(input_ids)
    logits = outputs.logits

# logits shape will be: [batch_size, sequence_length, vocab_size]
print(f"Logits shape: {logits.shape}")

# To get the probability distribution for the token AFTER "GATTACA...":
# You take the logits from the very last token in the sequence.
last_token_logits = logits[0, -1, :]
print(f"Logits for the next token: {last_token_logits.shape}")

probs = torch.softmax(last_token_logits, dim=-1)

llm_prob_model = LLMProbabilityModel(model, tokenizer, device)
uncompressed_len = llm_prob_model.compute_distributions(sequence, 35000, 4, max_length)

coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

compressed = coder.encode()
decompressed = coder.decode(compressed, uncompressed_len)
decompressed = [int(tok_id) for tok_id in decompressed]
decompressed_seq = tokenizer.decode(decompressed)

assert sequence == decompressed_seq
comp_percentage = compression_percentage(len(compressed), sequence)
bpb = bits_per_base(len(compressed), len(sequence))
print(comp_percentage)
print(bpb)

## DNAGPT2
from llm_and_compression.utils.hub import get_model, get_tokenizer

vocab_size = 128

tokenizer = get_tokenizer(f"DNAGPT2_{vocab_size}")
model = get_model(f"DNAGPT2_{vocab_size}", device)

llm_prob_model = LLMProbabilityModel(model, tokenizer, device)
uncompressed_len = llm_prob_model.compute_distributions(
    sequence, 35000, 4, model.config.n_positions
)

coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

compressed = coder.encode()
decompressed = coder.decode(compressed, uncompressed_len)
decompressed = [int(tok_id) for tok_id in decompressed]
decompressed_seq = tokenizer.decode(decompressed)

assert sequence == decompressed_seq
comp_percentage = compression_percentage(len(compressed), sequence)
bpb = bits_per_base(len(compressed), len(sequence))
print(comp_percentage)
print(bpb)
