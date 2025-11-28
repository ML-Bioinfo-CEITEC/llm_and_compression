from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.probability_models.GPTProbabilityModel import (
    GPTProbabilityModel,
)


def compress(
    dna_seq: str,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: str,
    context_size=1024,
    decompress: bool = False,
) -> tuple[list[int], GPTProbabilityModel]:
    """
    Runs the compression pipeline on a given DNA sequence, using given tokenizer and language model
    """
    if model.config is not None:
        assert context_size <= model.config.n_positions
    llm_prob_model = GPTProbabilityModel(model, tokenizer, device)
    print("-> tokenizing the sequence and computing the distributions")
    uncompressed_len = llm_prob_model.compute_token_distributions(
        dna_seq, scale_factor=32768, stride=256, max_context_len=context_size
    )
    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)
    print("-> Encoding the sequence")
    compressed_bits = coder.encode()
    if decompress:
        decompressed = coder.decode(compressed_bits, uncompressed_len)

        assert llm_prob_model.input_ids == decompressed

    return compressed_bits, llm_prob_model
