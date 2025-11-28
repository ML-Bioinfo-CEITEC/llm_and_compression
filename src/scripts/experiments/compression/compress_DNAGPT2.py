import datetime as dt
from pathlib import Path

import polars as pl
import torch

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.compress import compress
from llm_and_compression.probability_models.GPTProbabilityModel import (
    GPTProbabilityModel,
)
from llm_and_compression.utils.hub import get_model, get_tokenizer
from llm_and_compression.utils.io import write_stats
from llm_and_compression.utils.sequence_complexity import (
    compute_information_content,
)

from .compression_statistics import get_stats


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")


def compress_GPT(
    dna_seq: str,
    output_table_path: str | None,
    run_name: str,
    hf_model_repo: str,
    information_content_output_path: Path | None = None,
):
    model = get_model(hf_model_repo, DEVICE)
    tokenizer = get_tokenizer(hf_model_repo)
    uncompressed_len = len(tokenizer.encode(dna_seq))

    started = dt.datetime.now()
    compressed_bits, llm_prob_model = compress(
        dna_seq, model, tokenizer, DEVICE, decompress=False
    )
    finished = dt.datetime.now()
    stats = get_stats(len(compressed_bits), dna_seq, False)

    if information_content_output_path:
        inf_content_df = compute_information_content(llm_prob_model, run_name)
        inf_content_df.write_csv(
            information_content_output_path, separator="\t", include_header=False
        )

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "started": started,
            "finished": finished,
            "method": "GPT",
            "model": hf_model_repo,
            "len_raw": len(dna_seq),
            "n_tokens": uncompressed_len,
            "n_bits": len(compressed_bits),
            "seq_complexity": stats["complexity"],
            "seq_entropy": stats["entropy"],
            "bpb": stats["bpb"],
            "compression_percentage": stats["comp_percentage"],
        }
    )
    print(run_df)
    if output_table_path:
        print(f"-> writing encoding statistics into {output_table_path}")
        write_stats(run_df, Path(output_table_path))
    return run_df


def compress_GPT_streamed(
    dna_seq: str,
    output_table_path: str | None,
    run_name: str | None,
    hf_model_repo: str,
):
    model = get_model(hf_model_repo, DEVICE)
    tokenizer = get_tokenizer(hf_model_repo)
    uncompressed_len = len(tokenizer.encode(dna_seq))

    llm_prob_model = GPTProbabilityModel(model, tokenizer, DEVICE)
    coder = Coder(llm_prob_model)

    started = dt.datetime.now()
    compressed_bits = llm_prob_model.encode_chunked(dna_seq, coder)
    finished = dt.datetime.now()
    stats = get_stats(len(compressed_bits), dna_seq, False)

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "started": started,
            "finished": finished,
            "method": "GPT",
            "model": hf_model_repo,
            "len_raw": len(dna_seq),
            "n_tokens": uncompressed_len,
            "n_bits": len(compressed_bits),
            "seq_complexity": stats["complexity"],
            "seq_entropy": stats["entropy"],
            "bpb": stats["bpb"],
            "compression_percentage": stats["comp_percentage"],
        }
    )
    print(run_df)
    if output_table_path:
        print(f"-> writing encoding statistics into {output_table_path}")
        write_stats(run_df, Path(output_table_path))
    return run_df
