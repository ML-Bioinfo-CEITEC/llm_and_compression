from typing import Iterable

import numpy as np
import polars as pl
import torch

from llm_and_compression.probability_models.GPTProbabilityModel import (
    GPTProbabilityModel,
)


def information_content_per_token(llm_prob_model: GPTProbabilityModel):
    results = []
    for i, token_id in enumerate(llm_prob_model.input_ids):
        cdf_for_this_step = llm_prob_model.cdfs[i]

        total_freq = int(cdf_for_this_step[-1])

        high = int(cdf_for_this_step[token_id])
        low = int(cdf_for_this_step[token_id - 1]) if token_id > 0 else 0

        probability = (high - low) / total_freq

        information_content = -np.log2(probability)
        results.append(information_content)
    return np.array(results)


def compute_information_content(
    llm_prob_model: GPTProbabilityModel, chrom_name: str
) -> pl.DataFrame:
    inf_content = information_content_per_token(llm_prob_model)
    offsets = llm_prob_model.offset_mapping
    token_widths = np.array([offset[1] - offset[0] for offset in offsets])

    # basically bedgraph where the value is information content
    data = pl.DataFrame(
        {
            "chrom": chrom_name,
            "start": [offset[0] for offset in offsets],
            "end": [offset[1] for offset in offsets],
            "value": inf_content / token_widths,
        }
    )
    data = data.filter(pl.col("start") < pl.col("end"))
    return data


# https://en.wikipedia.org/wiki/Lempel%E2%80%93Ziv_complexity
def LZcomplexity(sequence: Iterable) -> float:
    complexity = 1
    prefix_length = 1
    length_component = 1
    max_length_component = 1
    pointer = 0

    while prefix_length + length_component <= len(sequence):
        if (
            sequence[pointer + length_component - 1]
            == sequence[prefix_length + length_component - 1]
        ):
            length_component += 1
        else:
            max_length_component = max(length_component, max_length_component)
            pointer += 1

            if pointer == prefix_length:
                complexity += 1
                prefix_length += max_length_component

                pointer = 0
                max_length_component = 1
            length_component = 1
    if length_component != 1:
        complexity += 1
    return complexity


# The sequence complexity of an unaligned end is calculated as the product of 'the observed vocabulary-usages' divided by 'the maximal possible vocabulary-usages', for word sizes from one to seven.
# https://resources.qiagenbioinformatics.com/manuals/clcgenomicsworkbench/900/index.php?manual=How_sequence_complexity_is_calculated.html
def seq_complexity(dna_seq: str) -> float:
    assert len(dna_seq) >= 8, "length of the dna sequence needs to be at least 8 bases"
    max_unique_per_kmer = {
        k: 4**k if len(dna_seq) >= 4**k else len(dna_seq) - (k - 1) for k in range(1, 8)
    }
    kmer_counts = {k: set() for k in range(1, 8)}
    for k in range(1, 8):
        for i in range(len(dna_seq)):
            kmer = dna_seq[i : i + k]
            if len(kmer) == k:
                kmer_counts[k].add(kmer)
    result = (
        torch.tensor(
            [len(kmer_counts[k]) / max_unique_per_kmer[k] for k in range(1, 8)]
        )
        .prod()
        .item()
    )
    return result


def seq_entropy(seq):
    occurences = dict()
    for item in seq:
        occurences[item] = occurences.get(item, 0) + 1

    size = len(seq)
    probs = np.array(list(occurences.values())) / size
    H = -np.sum(probs * np.log2(probs))

    return H
