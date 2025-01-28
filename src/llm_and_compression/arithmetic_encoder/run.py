import pandas as pd

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.LLMProbabilityModel import (
    LLMProbabilityModel,
)
from llm_and_compression.utils.compression_metrics import compression_percentage
from llm_and_compression.utils.sequence_complexity import LZcomplexity, seq_complexity


def run_pipeline(
    model,
    tokenizer,
    dna_sequence,
    device: str,
    batch_size=256,
    compute_seq_complexity=True,
    compute_LZ_complexity=True,
):
    llm_prob_model = LLMProbabilityModel(model, tokenizer, device)

    uncompressed_len = llm_prob_model.compute_distributions(
        dna_sequence, 35000, batch_size
    )

    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)
    encoded = coder.encode()

    compressed_percentage = compression_percentage(encoded, dna_sequence)
    if compute_seq_complexity:
        complexity = seq_complexity(dna_sequence)

    if compute_LZ_complexity:
        LZ_complexity = LZcomplexity(dna_sequence)

    compression_result = pd.DataFrame(
        {
            "seq": dna_sequence,
            "seq_length": len(dna_sequence),
            "n_tokens": uncompressed_len,
            "compression_percentage": compressed_percentage,
            "seq_complexity": complexity if compute_seq_complexity else None,
            "LZ_complexity": LZ_complexity if compute_LZ_complexity else None,
        },
        index=[0],
    )

    return compression_result
