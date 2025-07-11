import numpy as np
import torch
from transformers import AutoTokenizer, GPT2TokenizerFast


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
