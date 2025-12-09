import datetime as dt
from pathlib import Path

import polars as pl
import torch

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.probability_models.megaDNAProbabilityModel import (
    megaDNAProbabilityModel,
)
from llm_and_compression.tokenizers.FixedVocabTokenizer import FixedVocabTokenizer
from llm_and_compression.utils.io import write_stats
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)
from typing import Optional

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")


def compress_megaDNA(
    dna_seq: str,
    output_table_path: Optional[str] = None,
    run_name: Optional[str] = None,
):
    vocab = {"**": 0, "A": 1, "T": 2, "C": 3, "G": 4, "#": 5}

    tokenizer = FixedVocabTokenizer(vocab, 1024)
    model = torch.load(
        "/home/jovyan/diplomka/llm_and_compression/results/models/megaDNA_phage_145M.pt",
        map_location=torch.device(DEVICE),
        weights_only=False,
    )

    llm_prob_model = megaDNAProbabilityModel(model, tokenizer, DEVICE)

    print("Beginning to compute token distributions")

    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)
    started = dt.datetime.now()
    compressed_bits = llm_prob_model.encode_chunked(
        dna_seq, coder, scale_factor=2**15, max_context_len=96000, stride=48000
    )
    finished = dt.datetime.now()
    comp_percentage = compression_percentage(len(compressed_bits), dna_seq)
    bpb = bits_per_base(len(compressed_bits), len(dna_seq))

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "started": started,
            "finished": finished,
            "method": "megaDNA",
            "model": "megaDNA_phage_145M.pt",
            "len_raw": len(dna_seq),
            "n_tokens": len(llm_prob_model.input_ids),
            "n_bits": len(compressed_bits),
            "bpb": bpb,
            "compression_percentage": comp_percentage,
        }
    )

    print(run_df)
    if output_table_path:
        print(f"-> writing encoding statistics into {output_table_path}")
        write_stats(run_df, Path(output_table_path))
    return run_df
