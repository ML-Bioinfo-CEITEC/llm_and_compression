import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2TokenizerFast


# adapted from https://huggingface.co/docs/transformers/perplexity
def compute_perplexity(
    model: AutoModelForCausalLM, seq: str, tokenizer: AutoTokenizer, device: str
):
    """
    Computes the perplexity measure of the given language model
    """
    encodings = tokenizer(seq, return_tensors="pt")

    max_length = model.config.n_positions
    stride = 512
    seq_len = encodings.input_ids.size(1)

    nll_sum = 0.0
    n_tokens = 0
    prev_end_loc = 0
    for begin_loc in tqdm(range(0, seq_len, stride)):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc  # may be different from stride on last loop
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)

            # loss is calculated using CrossEntropyLoss which averages over valid labels
            # N.B. the model only calculates loss over trg_len - 1 labels, because it internally shifts the labels
            # to the left by 1.
            neg_log_likelihood = outputs.loss

        # Accumulate the total negative log-likelihood and the total number of tokens
        num_valid_tokens = (
            (target_ids != -100).sum().item()
        )  # number of valid tokens in target_ids
        batch_size = target_ids.size(0)
        num_loss_tokens = (
            num_valid_tokens - batch_size
        )  # subtract batch_size due to internal label shift
        nll_sum += neg_log_likelihood * num_loss_tokens
        n_tokens += num_loss_tokens

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    avg_nll = nll_sum / n_tokens  # average negative log-likelihood per token
    perplexity = torch.exp(avg_nll).cpu().item()
    return perplexity


def vocabulary_coverage(tokenizer: AutoTokenizer, sequences: list[str]) -> float:
    """Calculates the vocabulary coverage of the tokenizer on the given sequences.
    Coverage is defined as the ratio of unique tokens in the sequences to the total number of tokens in the tokenizer's vocabulary."""

    all_tokens = []
    for seq in sequences:
        all_tokens.extend(tokenizer.encode(seq))
    unique_tokens = set(all_tokens)
    coverage = len(unique_tokens) / len(tokenizer)
    return coverage


def compression_percentage(
    compressed_bits: int, uncompresed: str | list[int], uncompressed_vocab_size=4
) -> float:
    """Computes compression percentage (how much space we saved by compression)

    Parameters
    ----------
    compressed_bits : int
        number of bits of the compressed representation
    uncompresed : str | List[int]
        an uncompressed sequence. Can either be raw DNA string of A, C, G, T (2bits) or
        list of token ids
    uncompressed_vocab_size : int, optional
        the number of distinct values in uncompressed sequence

    Returns
    -------
    float
        percentage indicating how much compression we achieved
    """
    percentage = (
        1 - (compressed_bits) / (len(uncompresed) * np.log2(uncompressed_vocab_size))
    ) * 100
    return percentage


def bits_per_base(compressed_size_bits: int, number_of_bases: int) -> float:
    return compressed_size_bits / number_of_bases


def bytes_per_token(
    tokenizer: GPT2TokenizerFast | AutoTokenizer, dna_seq: str
) -> float:
    """
    bytes per token is calculated by dividing the number of UTF-8 bytes by the number of tokens produced by the tokenizer on a given text.
    """
    tokens = tokenizer.encode(dna_seq, return_tensors="pt").tolist()[0]
    num_tokens = len(tokens)
    num_seq_bytes = len(
        dna_seq.encode("utf-8")
    )  # since {A, C, G, T} are ascii characters, each base / letter is guaranteed to be a single byte
    return num_seq_bytes / num_tokens


def tokenizer_compression_ratio(n_bases: int, vocab_size: int, n_tokens: int):
    return (1 - (np.log2(vocab_size) * n_tokens) / (2 * n_bases)) * 100


def tokenizer_compression_percentage_batch(
    n_bases: torch.tensor, vocab_size: int, n_tokens: torch.tensor
):
    """fixed-length encoding of raw bases to a fixed-length encoding of token IDs."""
    return (1 - (np.log2(vocab_size) * n_tokens) / (2 * n_bases)) * 100
