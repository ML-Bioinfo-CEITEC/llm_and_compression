from collections import Counter

import numpy as np

from llm_and_compression.arithmetic_encoder.LLMProbabilityModel import (
    LLMProbabilityModel,
)


class BaselineProbabilityModel(LLMProbabilityModel):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.vocab_size
        self.symbols = list(range(self.vocab_size))
        self.cdfs = None
        self.input_ids = None

    def _tokenize(self, dna_seq: str):
        tokenizer_output = self.tokenizer(dna_seq, add_special_tokens=False)
        self.input_ids = tokenizer_output["input_ids"]

    def compute_token_distributions(self, dna_seq: str, scale_factor: int = 32767):
        self.input_ids = self.tokenizer(dna_seq, add_special_tokens=False)["input_ids"]

        # Calculate freq of each token
        counts = Counter(self.input_ids)

        probs = np.zeros(self.vocab_size)
        for token_id, count in counts.items():
            probs[token_id] = count

        probs += 1
        probs /= probs.sum()

        cdf = probs.cumsum()
        cdf = self._scale_fix_cdf(cdf, scale_factor)

        # The CDF is the same for every token
        self.cdfs = np.array([cdf] * len(self.input_ids), dtype=np.uint16)
        return len(self.input_ids)
