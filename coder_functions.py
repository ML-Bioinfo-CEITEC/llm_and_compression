from functools import reduce
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import sequence_complexity
from arithmetic_encoder.coder import Coder
from arithmetic_encoder.LanguageModelAE import LanguageModelAE


@torch.no_grad()
def next_token_cdf(model, input_ids: List[int], device="cuda") -> Dict[int, float]:
    """This function predicts probability distribution of the next token based on a list of previous tokens.

    Parameters
    ----------
    input_ids : List[int]
        List of token ids
    device : str, optional
        device to send the computations to, by default 'cuda'

    Returns
    -------
    Dict[int, float]
        dictionary specifying the probability distribution over token ids

    Examples
    --------
    >>> from transformers import AutoTokenizer, AutoModelForCausalLM
    >>> tokenizer = AutoTokenizer.from_pretrained("dnagpt/human_gpt2-v1")
    >>> model = GPT2LMHeadModel.from_pretrained("dnagpt/human_gpt2-v1")
    >>> dna = "AACGTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC"
    >>> input_ids = tokenizer.encode(dna, return_tensors='pt').tolist()[0]
    >>> cdf = next_token_probs(input_ids)
    """
    input_tensor = torch.tensor(input_ids).unsqueeze(0).to(device)

    outputs = model(input_tensor)
    logits = outputs.logits[:, -1, :]
    probs = torch.softmax(logits, dim=-1)
    probs_array = probs.cpu().numpy()[0]
    cdf = probs_array.cumsum()

    return cdf


def scale_cdf(cdf, scale_factor=50000):
    scaled = np.round(cdf * scale_factor).astype(int)
    if scaled[0] == 0:
        scaled[0] = 1
    for token, scaled_prob in enumerate(scaled):
        if token > 0 and scaled[token - 1] >= scaled_prob:
            scaled[token] = scaled[token - 1] + 1

    # pdf = []
    # for token, scaled_prob in enumerate(scaled):
    #     if token == 0:
    #         pdf.append(scaled_prob / scale_factor)
    #     else:
    #         pdf.append((scaled[token] - scaled[token - 1]) / scale_factor)
    # print(sum(pdf))

    return scaled


def precompute_cdfs(
    model, token_ids, vocab_size, device="cuda", scale_factor=50000, max_context_len=50
):
    contexts = [
        token_ids[max(0, i - max_context_len) : i] for i in range(1, len(token_ids))
    ]
    start_cdf = scale_cdf(
        np.array([[1 / vocab_size for _ in range(vocab_size)]]).cumsum()
    )

    token_cdfs = [
        next_token_cdf(model, context, device)
        for context in tqdm(contexts, desc="token prediction: ")
    ]
    scaled_cdfs = [
        scale_cdf(cdf, scale_factor) for cdf in tqdm(token_cdfs, desc="scaling: ")
    ]
    # Stack the CDFs into a 2D numpy array
    cdfs_result = np.vstack([start_cdf] + scaled_cdfs)

    assert len(token_ids) == len(cdfs_result)
    return cdfs_result


@torch.no_grad()
def next_token_cdf_batch(model, ids_batch, attention_masks=None, device="cuda"):
    assert ids_batch is not None, "ids_batch cannot be None"
    batch = torch.tensor(ids_batch).to(device)
    masks = (
        torch.tensor(attention_masks).to(device)
        if attention_masks is not None
        else None
    )

    outputs = model(batch, attention_mask=masks)

    if masks is not None:
        last_non_pad_indices = masks.sum(dim=1) - 1
    else:
        last_non_pad_indices = torch.tensor([len(seq) - 1 for seq in ids_batch]).to(
            device
        )

    # Select logits for the last non-padded token of each sequence
    batch_size, seq_len, vocab_size = outputs.logits.shape

    logits = outputs.logits[torch.arange(batch_size), last_non_pad_indices]
    probs = torch.softmax(logits, dim=-1)
    probs_array = probs.cpu().numpy()
    cdf = probs_array.cumsum(axis=1)

    return cdf


def precompute_cdfs_batch(
    model,
    tokenizer,
    token_ids,
    vocab_size,
    device="cuda",
    scale_factor=50000,
    batch_size=32,
    max_context_len=50,
):
    contexts = [
        token_ids[i - max_context_len : i] if i > max_context_len else token_ids[:i]
        for i in range(1, len(token_ids))
    ]
    # When we predict the first token, we don't have any previous context => the start cdf will be uniform
    start_cdf = scale_cdf(
        np.array([[1 / vocab_size for _ in range(vocab_size)]]).cumsum(), scale_factor
    )

    results = []

    for i in tqdm(range(0, len(token_ids), batch_size)):
        batch_contexts = contexts[i : i + batch_size]

        if not batch_contexts:
            continue

        assert tokenizer.pad_token_id is not None, (
            "Tokenizer has no padding token defined"
        )
        # Pad sequences in the batch
        padded_contexts = [
            context + [tokenizer.pad_token_id] * (max_context_len - len(context))
            for context in batch_contexts
        ]
        # prepare attention mask
        attention_mask = [
            [0 if token == tokenizer.pad_token_id else 1 for token in context]
            for context in padded_contexts
        ]
        assert attention_mask is not None, "attention mask cannot be None"
        assert padded_contexts is not None, "padded_contexts cannot be None"

        batch_cdfs = next_token_cdf_batch(
            model, padded_contexts, attention_mask, device=device
        )
        results.append(batch_cdfs)

    stacked_cdfs = np.concatenate(results)
    scaled_cdfs = np.apply_along_axis(
        scale_cdf, 1, stacked_cdfs, scale_factor=scale_factor
    )
    stacked_cdfs = scaled_cdfs.reshape(-1, scaled_cdfs.shape[-1])
    cdfs_result = np.insert(stacked_cdfs, 0, start_cdf, axis=0)
    cdfs_result = cdfs_result.astype(
        np.uint32
    )  # casting to uint16 to save memory TODO changed this momentarily to 32 to try out the larger tokenizer (25000), with 16 bits it would overflow the 2^16 and compression would crash
    return cdfs_result


def save_array(arr, filename):
    """
    Save a large numpy array to disk using memory mapping.

    Parameters:
    arr: numpy.ndarray - The array to save
    filename: str - The filename to save to
    """
    # Save array with memory mapping
    fp = np.memmap(filename, dtype=arr.dtype, mode="w+", shape=arr.shape)
    fp[:] = arr[:]
    # Flush to disk
    fp.flush()
    del fp


def np_search_sequence(a, seq, distance=1):
    return np.where(
        reduce(
            lambda a, b: a & b,
            (
                (
                    np.concatenate(
                        [
                            (a == s)[i * distance :],
                            np.zeros(i * distance, dtype=np.uint8),
                        ],
                        dtype=np.uint8,
                    )
                )
                for i, s in enumerate(seq)
            ),
        )
    )[0]


def compression_percentage(
    compressed: List[int], uncompresed: str | List[int], uncompressed_vocab_size=4
) -> float:
    """Computes compression percentage (how much space we saved by compression)

    Parameters
    ----------
    compressed : List[int]
        a sequence of 0 and 1 (1bit)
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
        1
        - (len(compressed) * np.log2(2))
        / (len(uncompresed) * np.log2(uncompressed_vocab_size))
    ) * 100
    return percentage


def run_pipeline(
    model,
    tokenizer,
    dna_sequence,
    vocab_size,
    batch_size=256,
    compute_seq_complexity=True,
    compute_LZ_complexity=True,
):
    tokens = tokenizer.encode(dna_sequence, return_tensors="pt").tolist()[0]
    token_cdfs = precompute_cdfs_batch(
        model, tokenizer, tokens, vocab_size=vocab_size, batch_size=batch_size
    )

    languageModel = LanguageModelAE(token_cdfs, list(range(vocab_size)))
    coder = Coder(languageModel, state_bits=64, reset_model_after_finish=True)
    encoded = coder.encode(tokens)

    compressed_percentage = compression_percentage(encoded, dna_sequence)
    if compute_seq_complexity:
        complexity = sequence_complexity.seq_complexity(dna_sequence)

    if compute_LZ_complexity:
        LZ_complexity = sequence_complexity.LZcomplexity(dna_sequence)

    compression_result = pd.DataFrame(
        {
            "seq": dna_sequence,
            "seq_length": len(dna_sequence),
            "n_tokens": len(tokens),
            "compression_percentage": compressed_percentage,
            "seq_complexity": complexity if compute_seq_complexity else None,
            "LZ_complexity": LZ_complexity if compute_LZ_complexity else None,
        },
        index=[0],
    )

    return compression_result
