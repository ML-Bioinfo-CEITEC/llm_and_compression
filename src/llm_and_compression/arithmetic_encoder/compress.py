from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.LLMProbabilityModel import (
    LLMProbabilityModel,
)
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)


def compress(
    dna_seq: str,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: str,
    batch_size=64,
    context_size=128,
):
    """
    Runs the compression pipeline on a given DNA sequence, using given tokenizer and language model
    """
    assert context_size <= model.config.n_positions
    llm_prob_model = LLMProbabilityModel(model, tokenizer, device)
    uncompressed_len = llm_prob_model.compute_distributions(
        dna_seq, 35000, batch_size, context_size
    )
    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

    compressed = coder.encode()
    decompressed = coder.decode(compressed, uncompressed_len)

    assert llm_prob_model.input_ids == decompressed
    comp_percentage = compression_percentage(len(compressed), dna_seq)
    bpb = bits_per_base(len(compressed), len(dna_seq))
    return comp_percentage, bpb
