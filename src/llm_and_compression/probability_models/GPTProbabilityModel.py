from typing import Dict

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.probability_models.LLMProbabilityModel import (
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
    def encode_chunked(
        self,
        dna_seq: str,
        coder: Coder,
        scale_factor: int = 32767,
        max_positions: int = 1024,
    ):
        self._tokenize(dna_seq)

        assert max_positions <= self.model.config.n_positions, (
            "max_positions is greater than the model's maximum"
        )

        uniform_prob = np.full(self.vocab_size, 1 / self.vocab_size, dtype=np.float32)
        uniform_cdf = uniform_prob.cumsum()
        start_cdf = self._scale_fix_cdf(uniform_cdf, scale_factor=scale_factor)

        coder.encode_chunk(
            torch.tensor([self.input_ids[0]], device=self.device),
            np.array([start_cdf], dtype=np.uint32),
        )

        current_length = 0
        token_idx = 0

        with tqdm(total=len(self.input_ids), desc="Computing CDFs") as pbar:
            pbar.update(1)
            with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                while token_idx < len(self.input_ids):
                    # Calculate chunk size, ensuring we don't exceed position embedding limit
                    remaining_budget = max_positions - current_length
                    remaining_tokens = len(self.input_ids) - token_idx
                    chunk_size = min(remaining_budget, remaining_tokens)

                    chunk = torch.tensor(
                        [self.input_ids[token_idx : token_idx + chunk_size]],
                        device=self.device,
                    )

                    outputs = self.model(
                        input_ids=chunk,
                    )
                    current_length += chunk_size

                    logits = outputs.logits.to(dtype=torch.float32)
                    probs = torch.softmax(logits, dim=-1)
                    cdfs = probs.cpu().numpy().cumsum(axis=-1)
                    new_scaled_cdfs = np.apply_along_axis(
                        self._scale_fix_cdf,
                        axis=1,
                        arr=cdfs[0],
                        scale_factor=scale_factor,
                    )

                    # These CDFs predict tokens at positions [token_idx+1, token_idx+chunk_size]
                    # So we need to encode tokens [token_idx+1, token_idx+chunk_size]
                    tokens_to_encode_start = token_idx + 1
                    tokens_to_encode_end = min(
                        token_idx + chunk_size + 1, len(self.input_ids)
                    )
                    num_tokens_to_encode = tokens_to_encode_end - tokens_to_encode_start

                    if num_tokens_to_encode > 0:
                        tokens_to_encode = torch.tensor(
                            self.input_ids[tokens_to_encode_start:tokens_to_encode_end],
                            device=self.device,
                        )
                        cdfs_to_use = np.array(
                            new_scaled_cdfs[:num_tokens_to_encode], dtype=np.uint32
                        )
                        coder.encode_chunk(tokens_to_encode, cdfs_to_use)
                        pbar.update(num_tokens_to_encode)

                    token_idx += chunk_size

        coder.finish_encoding()
        return coder.encoded_result

    @torch.no_grad()
    def compute_token_distributions(
        self, dna_seq: str, scale_factor: int, stride: int, max_context_len: int
    ):
        self._tokenize(dna_seq)
        assert stride <= max_context_len, (
            "Stride must be smaller than the maximum context length of the model"
        )
        start_cdf = self._scale_fix_cdf(
            np.array([[1 / self.vocab_size for _ in range(self.vocab_size)]]).cumsum(),
            scale_factor,
        )

        num_tokens = len(self.input_ids)
        all_cdfs = np.zeros((num_tokens, self.vocab_size), dtype=np.uint16)
        all_cdfs[0] = start_cdf
        num_computed = 1

        start_window = 0

        with tqdm(total=num_tokens, desc="Computing CDFs") as pbar:
            pbar.update(1)

            with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                while num_computed < num_tokens:
                    if start_window >= num_tokens:
                        break

                    end_window = min(start_window + max_context_len, num_tokens)

                    input_chunk = torch.tensor(
                        self.input_ids[start_window:end_window], device=self.device
                    ).unsqueeze(0)

                    logits = self.model(input_ids=input_chunk, use_cache=True).logits[
                        :, :, : self.vocab_size
                    ]

                    first_new_logit_index = max(0, num_computed - start_window - 1)

                    logits_to_add = logits[:, first_new_logit_index:, :]
                    num_new_logits = logits_to_add.shape[1]

                    if num_computed + num_new_logits > num_tokens:
                        num_new_logits = num_tokens - num_computed
                        logits_to_add = logits_to_add[:, :num_new_logits, :]

                    if num_new_logits > 0:
                        probs = torch.softmax(logits_to_add, dim=-1)
                        probs_array = probs.cpu().to(torch.float32).numpy()[0]
                        cdfs = probs_array.cumsum(axis=1)
                        scaled_cdfs = np.apply_along_axis(
                            self._scale_fix_cdf, 1, cdfs, scale_factor=scale_factor
                        )
                        all_cdfs[num_computed : num_computed + num_new_logits] = (
                            scaled_cdfs
                        )
                        num_computed += num_new_logits
                        pbar.update(num_new_logits)

                    start_window += stride

            assert all_cdfs.shape[0] == num_tokens
        self.cdfs = all_cdfs
        return len(all_cdfs)
