import math

import torch
import torch.nn.functional as F

from llm_and_compression.utils.hub import get_model, get_tokenizer
from llm_and_compression.utils.io import read_fasta


@torch.no_grad()
def evaluate_bpb_hf(model, batches, token_bytes):
    """ """
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=model.device)
    total_bytes = torch.tensor(0, dtype=torch.int64, device=model.device)
    i = 0
    for x, y in batches:
        print(f"iteration: {i}")
        i = i + 1
        outputs = model(input_ids=x)
        logits = outputs.logits

        # The logit for the token at position `i` is used to predict the token at position `i+1`.
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = y[..., 1:].contiguous()

        loss2d = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        )

        y_flat_shifted = shift_labels.view(-1)

        if (y_flat_shifted < 0).any():
            valid = y_flat_shifted >= 0
            y_safe = torch.where(
                valid, y_flat_shifted, torch.zeros_like(y_flat_shifted)
            )
            num_bytes2d = torch.where(
                valid,
                token_bytes[y_safe],
                torch.zeros_like(y_flat_shifted, dtype=token_bytes.dtype),
            )
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
        else:
            num_bytes2d = token_bytes[y_flat_shifted]
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()

    total_nats = total_nats.item()
    total_bytes = total_bytes.item()

    if total_bytes == 0:
        return float("inf")

    bpb = total_nats / (math.log(2) * total_bytes)
    return bpb


def get_batches_standard(data, batch_size, sequence_length, device):
    """
    A standard and robust implementation for creating batches from a large sequence.
    """
    n = len(data)
    num_batches = n // (batch_size * sequence_length)

    if num_batches == 0:
        raise ValueError(
            f"Not enough data to create a single batch. Need {batch_size * sequence_length} tokens, but only have {n}."
        )

    data = data[: num_batches * batch_size * sequence_length]
    data = data.view(batch_size, -1)

    for i in range(0, data.size(1) - 1, sequence_length):
        seq_len = min(sequence_length, data.size(1) - 1 - i)

        x = data[:, i : i + seq_len].to(device)
        y = data[:, i + 1 : i + 1 + seq_len].to(device)
        yield x, y


def get_token_bytes(tokenizer, device):
    vocab_size = tokenizer.vocab_size
    special_set = set(tokenizer.all_special_tokens)
    token_strings = [tokenizer.decode([token_id]) for token_id in range(vocab_size)]
    token_bytes = []
    for token_id in range(vocab_size):
        token_str = token_strings[token_id]
        if token_str in special_set:
            token_bytes.append(0)  # special tokens not counted
        else:
            id_bytes = len(token_str.encode("utf-8"))  # UTF-8 byte length
            token_bytes.append(id_bytes)
    token_bytes = torch.tensor(token_bytes, dtype=torch.int32, device=device)
    return token_bytes


# sequence = "ACGTGGTAT" * 100
# total_sequence_length = len(sequence)


# batch_size = 1
# sequence_length = 512  # The context length of your model
# device = "cuda" if torch.cuda.is_available() else "cpu"

# data = torch.randint(0, vocab_size, (total_sequence_length,))
# # 3. Get the batch iterator
# batches = get_batches_standard(data, batch_size, sequence_length, device)

# total_steps = total_sequence_length // (batch_size * sequence_length)
# model = get_model("vojtam/DNAGPT2_128", device)

# evaluate_bpb_hf(model, batches, total_steps, token_bytes)


# seq, _ = read_fasta("data/chm13/chrM.fasta")


models_to_compare = [
    "vojtam/DNAGPT2_16",
    "vojtam/DNAGPT2_32",
    "vojtam/DNAGPT2_64",
    "vojtam/DNAGPT2_128",
    "vojtam/DNAGPT2_256",
    "vojtam/DNAGPT2_1024",
    "vojtam/DNAGPT2_2048",
    "vojtam/DNAGPT2_4096",
    "vojtam/DNAGPT2_8192",
]

seq, _ = read_fasta("data/TAIR10/Arabidopsis_thaliana.TAIR10.dna.chromosome.5.fa.gz")
seq = seq[:100000]
results_new = {}
for repo in models_to_compare:
    total_sequence_length = len(seq)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = get_tokenizer(repo)
    token_bytes = get_token_bytes(tokenizer, device)

    batch_size = 4
    sequence_length = 1024
    data = tokenizer.encode(seq, return_tensors="pt")[0]

    # data = torch.randint(0, vocab_size, (total_sequence_length,))
    # 3. Get the batch iterator
    batches = get_batches_standard(data, batch_size, sequence_length, device)

    model = get_model(repo, device)

    bpb = evaluate_bpb_hf(model, batches, token_bytes)
    results_new[repo] = bpb

    print(f"{repo}: {bpb:.4f} bpb")
