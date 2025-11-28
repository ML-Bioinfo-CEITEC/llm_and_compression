import datetime as dt
from pathlib import Path

import polars as pl
import torch
from cdgpt.model import CDGPT
from cdgpt.tokenizer import SentencePieceTokenizer

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.probability_models.CDGPTProbabilityModel import (
    CDGPTProbabilityModel,
)
from llm_and_compression.utils.io import write_stats
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)
from scripts.experiments.compression.compression_statistics import get_stats

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.inference_mode()
def compress_cdgpt(
    dna_seq: str,
    output_table_path: str | Path | None,
    run_name: str | None,
    model_path=Path("../../../results/models/cdgpt/CD-GPT-1b.pth"),
    tokenizer_path=Path("../../../results/models/cdgpt/tokenizer.model"),
):
    tokenizer = SentencePieceTokenizer(tokenizer_path.as_posix())
    state = torch.load(model_path, map_location=DEVICE)

    model = CDGPT(tokenizer.vocab_size, pad_id=tokenizer.pad_id).to(DEVICE)

    model.load_state_dict(state["model"], strict=True)

    model.eval()

    llm_prob_model = CDGPTProbabilityModel(model, tokenizer, DEVICE)

    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)
    started = dt.datetime.now()
    compressed_bits = llm_prob_model.encode_chunked(
        dna_seq, coder, scale_factor=2**17, max_context_len=1024, stride=512
    )
    finished = dt.datetime.now()
    comp_percentage = compression_percentage(len(compressed_bits), dna_seq)
    bpb = bits_per_base(len(compressed_bits), len(dna_seq))

    stats = get_stats(len(compressed_bits), dna_seq, compute_complexity=True)
    complexity = stats["complexity"]
    entropy = stats["entropy"]

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "started": started,
            "finished": finished,
            "method": "cdgpt",
            "len_raw": len(dna_seq),
            "n_tokens": len(llm_prob_model.input_ids),
            "n_bits": len(compressed_bits),
            "seq_complexity": complexity,
            "seq_entropy": entropy,
            "bpb": bpb,
            "compression_percentage": comp_percentage,
        }
    )
    if output_table_path:
        print(f"-> writing encoding statistics into {output_table_path}")
        write_stats(run_df, Path(output_table_path))
    print(run_df)
    return run_df
