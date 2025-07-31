from typing import Dict

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_and_compression.arithmetic_encoder.LLMProbabilityModel import (
    LLMProbabilityModel,
)


class HyenaProbabilityModel(LLMProbabilityModel):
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
        self.freq_total: int = 0
        self.uses_attention_mask = (
            "attention_mask" in self.model.forward.__code__.co_varnames
        )
        self.cdfs = None
        self.input_ids = None

    def _tokenize(self, dna_seq: str):
        tokenizer_output = self.tokenizer(dna_seq, add_special_tokens=False)
        self.input_ids = tokenizer_output["input_ids"]

    def compute_token_distributions(
        self,
        dna_seq: str,
        scale_factor: int = 32767,
        batch_size: int = 32,
        max_context_len: int = 64,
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
        # When we predict the first token, we don't have any previous context => the start cdf will be uniform
        start_cdf = self._scale_fix_cdf(
            np.array([[1 / self.vocab_size for _ in range(self.vocab_size)]]).cumsum(),
            scale_factor,
        )

        results = [start_cdf]
        for i in tqdm(range(0, len(token_ids), batch_size)):
            batch_contexts = contexts[i : i + batch_size]

            if not batch_contexts:
                continue

            assert self.tokenizer.pad_token_id is not None, (
                "Tokenizer has no padding token defined"
            )
            # Pad sequences in the batch

            longest_batch_context = max([len(context) for context in batch_contexts])
            padded_contexts = [
                context
                + [self.tokenizer.pad_token_id] * (longest_batch_context - len(context))
                for context in batch_contexts
            ]
            # prepare attention mask
            attention_mask = [
                [0 if token == self.tokenizer.pad_token_id else 1 for token in context]
                for context in padded_contexts
            ]
            assert attention_mask is not None, "attention mask cannot be None"
            assert padded_contexts is not None, "padded_contexts cannot be None"

            batch_cdfs = self._next_token_cdf_batch(padded_contexts, attention_mask)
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
    def _next_token_cdf_batch(self, ids_batch, attention_masks=None):
        assert ids_batch is not None, "ids_batch cannot be None"
        batch = torch.tensor(ids_batch).to(self.device).int()
        masks = (
            torch.tensor(attention_masks, dtype=torch.uint8, device=self.device)
            if attention_masks is not None
            else None
        )

        forward_kwargs = {"input_ids": batch}
        if self.uses_attention_mask:
            if attention_masks is None:
                raise ValueError(
                    "Model requires attention_mask, but it was not provided."
                )
            forward_kwargs["attention_mask"] = torch.tensor(
                attention_masks, dtype=torch.long, device=self.device
            )
        with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
            outputs = self.model(**forward_kwargs)

        if masks is not None:
            last_non_pad_indices = masks.sum(dim=1) - 1
        else:
            last_non_pad_indices = torch.tensor([len(seq) - 1 for seq in ids_batch]).to(
                self.device
            )

        del batch
        if masks is not None:
            del masks
        torch.cuda.empty_cache()

        # Select logits for the last non-padded token of each sequence
        batch_size, seq_len, vocab_size = outputs.logits.shape

        logits = outputs.logits[torch.arange(batch_size), last_non_pad_indices].to(
            dtype=torch.float16
        )

        # This fix is due to HyenaDNA which has vocab_size = 12 but
        # adds some padding tokens to get 16 tokens for better tensor alignment on GPUs
        # but this meant that the distribution for the first token (uniform) would have 12 numbers (I don't want to hardcode it to 16 - I want to use tokenizer's vocab size)
        # but all the others would have 16 which is a mismatch for tensors
        # slicing off the logits for padding tokens should not hurt the distribution too much
        # because the model should learn to give them absolutely miniscule probabilities anyway.
        true_vocab_size = self.vocab_size
        logits = logits[:, :true_vocab_size]

        probs = torch.softmax(logits, dim=-1)
        probs_array = probs.cpu().numpy()
        cdf = probs_array.cumsum(axis=1)

        del outputs, logits, probs
        torch.cuda.empty_cache()

        return cdf
