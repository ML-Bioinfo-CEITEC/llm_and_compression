from typing import Dict

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_and_compression.arithmetic_encoder.LLMProbabilityModel import (
    LLMProbabilityModel,
)


class CDGPTProbabilityModel(LLMProbabilityModel):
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
        tokenizer_output = self.tokenizer(dna_seq)
        self.input_ids = tokenizer_output

    def compute_token_distributions(
        self,
        dna_seq: str,
        scale_factor: int = 32767,
        batch_size: int = 32,
        max_context_len: int = 256,
    ):
        self._tokenize(dna_seq)

        self.cdfs = self._precompute_cdfs_batch(
            self.input_ids, scale_factor, batch_size, max_context_len
        )
        return len(self.input_ids)

    def _precompute_cdfs_batch(
        self,
        token_ids,
        scale_factor: int,
        batch_size: int = 32,
        max_context_len: int = 1024,
    ):
        def context_generator():
            for i in range(1, len(token_ids)):
                if i > max_context_len:
                    yield torch.tensor(
                        token_ids[i - max_context_len : i],
                    )
                else:
                    yield torch.tensor(token_ids[:i])

        start_cdf = self._scale_fix_cdf(
            np.array([[1 / self.vocab_size for _ in range(self.vocab_size)]]).cumsum(),
            scale_factor,
        )

        results = [start_cdf]
        context_iter = context_generator()

        for batch_start in tqdm(range(0, len(token_ids) - 1, batch_size)):
            batch_contexts = []
            for _ in range(min(batch_size, len(token_ids) - 1 - batch_start)):
                try:
                    batch_contexts.append(next(context_iter))
                except StopIteration:
                    break

            if not batch_contexts:
                break

            longest_batch_context = max(len(context) for context in batch_contexts)

            lengths = torch.tensor(
                [len(context) for context in batch_contexts], dtype=torch.long
            )
            longest_batch_context = lengths.max().item()

            padded_contexts = torch.nn.utils.rnn.pad_sequence(
                batch_contexts,
                batch_first=True,
                padding_value=self.tokenizer.pad_id,
            )

            valid_positions_mask = torch.arange(longest_batch_context).unsqueeze(
                0
            ) < lengths.unsqueeze(1)  # triangular mask
            padded_contexts = padded_contexts.to(self.device)
            valid_positions_mask = valid_positions_mask.to(self.device)

            batch_cdfs = self._next_token_cdf_batch(
                padded_contexts, valid_positions_mask
            )
            scaled_cdfs = np.apply_along_axis(
                self._scale_fix_cdf,
                1,
                batch_cdfs,
                scale_factor=scale_factor,
            )
            results.extend(scaled_cdfs)

        cdfs_result = np.array(results, dtype=np.uint32)
        return cdfs_result

    @torch.no_grad()
    def _next_token_cdf_batch(self, ids_batch, valid2d_mask):
        B, T = ids_batch.shape

        causal = (
            torch.tril(torch.ones(T, T, dtype=torch.bool, device=self.device))
            .unsqueeze(0)
            .unsqueeze(0)
        )
        q_valid = valid2d_mask.unsqueeze(2)  # (B,T,1)
        k_valid = valid2d_mask.unsqueeze(1)  # (B,1,T)
        attn_mask = causal & q_valid.unsqueeze(1) & k_valid.unsqueeze(1)  # (B,1,T,T)
        # shape = (batch_size, seq_len, vocab_size) = for each
        logits = self.model(input_ids=ids_batch, attention_mask=attn_mask)

        batch_size, seq_len, vocab_size = logits.shape
        last_non_pad_indices = valid2d_mask.sum(dim=1) - 1
        logits = logits[torch.arange(batch_size), last_non_pad_indices].to(
            dtype=torch.float16
        )
        logits = logits[:, : self.vocab_size]
        probs = torch.softmax(logits, dim=-1)

        probs_array = probs.cpu().numpy()
        cdf = probs_array.cumsum(axis=1)

        return cdf
