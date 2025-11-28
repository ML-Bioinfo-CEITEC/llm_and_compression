import datetime as dt
import gzip
from pathlib import Path

import polars as pl

from llm_and_compression.utils.io import write_stats
from .compression_statistics import get_stats


def compress_gzip(
    dna_seq: str, output_table_path: str | Path | None, run_name: str | None
):
    dna_seq_bytes = dna_seq.encode("ascii")

    print("-> Compressing the sequence")

    started = dt.datetime.now()
    compressed = gzip.compress(dna_seq_bytes, compresslevel=9)  # compressed bytes
    finished = dt.datetime.now()

    compressed_size_bits = len(compressed) * 8
    print(compressed_size_bits)
    print("-> computing statistics")

    stats = get_stats(compressed_size_bits, dna_seq)

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "started": started,
            "finished": finished,
            "model": "gzip",
            "len_raw": len(dna_seq),
            "n_tokens": 0,
            "seq_complexity": stats["complexity"],
            "seq_entropy": stats["entropy"],
            "bpb": stats["bpb"],
            "compression_percentage": stats["comp_percentage"],
        }
    )
    if output_table_path:
        print(f"-> writing encoding statistics into {output_table_path}")
        write_stats(run_df, Path(output_table_path))
