from typing import Dict

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_and_compression.arithmetic_encoder.LLMProbabilityModel import (
    LLMProbabilityModel,
)


class megaDNAProbabilityModel(LLMProbabilityModel):
    def __init__(
        self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, device: str
    ):
        self.model = model.to(device)
        self.device = device
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.vocab_size
        self.symbols = list(range(self.vocab_size))
        self.num_symbols = len(self.symbols)
        self.freq: Dict[int, int] = {}
        self.context = []
        self.pad_token_id = 0
        self.freq_total: int = 0
        self.uses_attention_mask = (
            "attention_mask" in self.model.forward.__code__.co_varnames
        )
        self.cdfs = None
        self.input_ids = None

    def _tokenize(self, dna_seq: str):
        self.input_ids = self.tokenizer.encode(dna_seq)

    def compute_token_distributions(
        self,
        dna_seq: str,
        scale_factor: int = 32767,
        batch_size: int = 32,
        max_context_len: int = 1024,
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
        contexts = [
            token_ids[i - max_context_len : i] if i > max_context_len else token_ids[:i]
            for i in range(1, len(token_ids))
        ]

        start_cdf = self._scale_fix_cdf(
            np.array([[1 / self.vocab_size for _ in range(self.vocab_size)]]).cumsum(),
            scale_factor,
        )

        results = [start_cdf]
        for i in tqdm(range(0, len(contexts), batch_size)):
            batch_contexts = contexts[i : i + batch_size]

            if not batch_contexts:
                continue

            # Pad sequences in the batch
            longest_batch_context = max([len(context) for context in batch_contexts])

            padded_contexts = [
                context + [self.pad_token_id] * (longest_batch_context - len(context))
                for context in batch_contexts
            ]
            attention_masks = torch.tensor(
                [
                    [
                        0 if token == self.tokenizer.pad_token_id else 1
                        for token in context
                    ]
                    for context in padded_contexts
                ],
                dtype=torch.uint8,
                device=self.device,
            )
            batch_cdfs = self._next_token_cdf_batch(padded_contexts, attention_masks)
            scaled_cdfs = np.apply_along_axis(
                self._scale_fix_cdf,
                1,
                batch_cdfs,
                scale_factor=scale_factor,
            )
            results.extend(scaled_cdfs)

            del batch_cdfs, scaled_cdfs
            torch.cuda.empty_cache()

        cdfs_result = np.array(results, dtype=np.uint16)
        return cdfs_result

    @torch.no_grad()
    def _next_token_cdf_batch(self, ids_batch, attention_masks):
        # shape: (batch_size, max_context_len (or longest non-padded context, whichever is smaller))
        batch = torch.tensor(ids_batch, dtype=torch.long).to(self.device)

        # shape = (batch_size, seq_len, vocab_size) = for each
        logits = self.model(batch, return_value="logits")

        batch_size, seq_len, vocab_size = logits.shape
        last_non_pad_indices = attention_masks.sum(dim=1) - 1
        logits = logits[torch.arange(batch_size), last_non_pad_indices].to(
            dtype=torch.float16
        )

        probs = torch.softmax(logits, dim=-1)
        probs_array = probs.cpu().numpy()
        cdf = probs_array.cumsum(axis=1)

        del batch, logits, probs
        torch.cuda.empty_cache()

        return cdf
