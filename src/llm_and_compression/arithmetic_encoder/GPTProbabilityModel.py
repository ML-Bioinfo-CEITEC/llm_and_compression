from typing import Dict

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_and_compression.arithmetic_encoder.LLMProbabilityModel import (
    LLMProbabilityModel,
)


def memory_usage():
    print(f"Allocated: {torch.cuda.memory_allocated() / 1e6:.2f} MB")
    print(f"Reserved: {torch.cuda.memory_reserved() / 1e6:.2f} MB")
    print(torch.cuda.memory_summary())


class GPTProbabilityModel(LLMProbabilityModel):
    """model to be plugged into AECompressor"""

    def __init__(
        self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, device: str
    ):
        self.model = model.to(device)
        self.uses_attention_mask = (
            "attention_mask" in self.model.forward.__code__.co_varnames
        )
        self.tokenizer = tokenizer
        self.device = device
        self.vocab_size = tokenizer.vocab_size
        self.symbols = list(range(self.vocab_size))
        self.num_symbols = len(self.symbols)
        self.freq: Dict[int, int] = {}
        self.context = []
        self.freq_total: int = 0
        self.cdfs = None
        self.input_ids = None
        self.offset_mapping = None

    def _tokenize(self, dna_seq: str):
        tokenizer_output = self.tokenizer(
            dna_seq, add_special_tokens=False, return_offsets_mapping=True
        )
        self.offset_mapping = tokenizer_output["offset_mapping"]
        self.input_ids = tokenizer_output["input_ids"]

    @torch.no_grad()
    def compute_token_distributions(
        self,
        dna_seq: str,
        scale_factor: int = 32767,
        max_positions: int = 1024,
    ):
        """
        Computes token CDFs using KV cache with periodic resets.
        This version should be much faster than the batched sliding window (_precompute_cdfs_batch)
        with only a very small degradation in compression - when the kv cache resets, we are predicting context-free
        """
        self._tokenize(dna_seq)

        assert max_positions <= self.model.config.n_positions, (
            "max_positions is greater than the model's maximum"
        )
        all_scaled_cdfs = []

        uniform_prob = np.full(self.vocab_size, 1 / self.vocab_size, dtype=np.float32)
        uniform_cdf = uniform_prob.cumsum()
        start_cdf = self._scale_fix_cdf(uniform_cdf, scale_factor=scale_factor)
        all_scaled_cdfs.append(start_cdf)

        past_key_values = None
        current_length = 0
        with tqdm(total=len(self.input_ids), desc="Computing CDFs") as pbar:
            pbar.update(1)  # for the uniform cdf
            with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                i = 0
                while len(all_scaled_cdfs) < len(self.input_ids):
                    # Calculate chunk size, ensuring we don't exceed position embedding limit
                    remaining_budget = max_positions - current_length
                    remaining_tokens = len(self.input_ids) - i
                    chunk_size = min(remaining_budget, remaining_tokens)

                    if chunk_size <= 0:
                        # Reset KV cache when we hit the limit
                        past_key_values = None
                        current_length = 0
                        continue

                    chunk = torch.tensor(
                        [self.input_ids[i : i + chunk_size]], device=self.device
                    )

                    outputs = self.model(
                        input_ids=chunk,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = outputs.past_key_values
                    current_length += chunk_size

                    logits = outputs.logits.to(dtype=torch.float32)
                    probs = torch.softmax(logits, dim=-1)
                    cdfs = probs.cpu().numpy().cumsum(axis=-1)
                    scaled_cdfs = np.apply_along_axis(
                        self._scale_fix_cdf,
                        axis=1,
                        arr=cdfs[0],
                        scale_factor=scale_factor,
                    )
                    all_scaled_cdfs.extend(scaled_cdfs)

                    i += chunk_size
                    pbar.update(chunk_size)

        if len(all_scaled_cdfs) > 1:
            all_scaled_cdfs = all_scaled_cdfs[
                :-1
            ]  # we are not interested in prediction beyond the very last token, so remove the last cdf
        self.cdfs = np.array(all_scaled_cdfs, dtype=np.uint16)
        assert len(self.cdfs) == len(self.input_ids), (
            f"CDF length {len(self.cdfs)} != input_ids length {len(self.input_ids)}"
        )
        return len(self.input_ids)
