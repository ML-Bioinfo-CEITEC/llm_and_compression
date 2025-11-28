import polars as pl

from llm_and_compression.arithmetic_encoder.compress import compress
from llm_and_compression.utils.sequence_complexity import (
    compute_information_content,
)


def nonN_blocks(seq: str):
    blocks = []
    i, L = 0, len(seq)
    while i < L:
        # skip Ns
        if seq[i] in "Nn":
            i += 1
            continue
        j = i
        while j < L and seq[j] not in "Nn":
            j += 1
        blocks.append((i, j))  # [start,end) in ORIGINAL coords
        i = j
    return blocks


def compute_inf_content_blocks(
    dna_seq: str,
    chrom: str,
    model,
    tokenizer,
    device,
) -> pl.DataFrame:
    dfs = []
    for start, end in nonN_blocks(dna_seq):
        print(f"start: {start} | end: {end}")
        subseq = dna_seq[start:end]  # contains no 'N'

        _, llm_prob_model = compress(subseq, model, tokenizer, device)
        df = compute_information_content(llm_prob_model, chrom)
        # shift to original reference coordinates
        df = df.with_columns(
            pl.col("start") + start,
            pl.col("end") + start,
        )
        dfs.append(df)
    return (
        pl.concat(dfs, how="vertical")
        if dfs
        else pl.DataFrame({"chrom": [], "start": [], "end": [], "value": []})
    )
