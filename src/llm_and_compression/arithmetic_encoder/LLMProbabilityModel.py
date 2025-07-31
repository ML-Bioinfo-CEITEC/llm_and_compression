from abc import abstractmethod
from typing import List, Union

from llm_and_compression.arithmetic_encoder.ProbabilityModelAbstract import (
    ProbabilityModel,
)


class LLMProbabilityModel(ProbabilityModel):
    def get_total(self, position: int):
        total = int(
            self.cdfs[position][self.symbols[-1]]
        )  # the last element of the cdf array will be the total
        if total == 0:
            raise ValueError(
                "Sum of cdf is 0! The cdf has probably overflown the given type's precision"
            )
        return total

    def get_low(self, symbol: int, position: int):
        if symbol == 0:
            return 0
        return int(self.cdfs[position][symbol - 1])

    def get_high(self, symbol: int, position: int):
        return int(self.cdfs[position][symbol])

    def update_table(self, symbol: int):
        self.freq[symbol] = self.freq.get(symbol, 0) + 1

    def reset_state(self):
        self.context = []
        self.freq_total: int = 0

    def find_correct_interval_binsearch(self, target: int, position: int):
        symbols = self.symbols

        left = 0
        right = len(self.symbols) - 1
        result = 0
        while left <= right:
            mid = (left + right) // 2
            low = self.get_low(mid, position)
            if low <= target:
                result = mid
                left = mid + 1
            else:
                right = mid - 1
        return symbols[result]

    @property
    def input_ids(self) -> List[Union[int, str]]:
        return getattr(self, "_input_ids", [])

    @input_ids.setter
    def input_ids(self, value: List[Union[int, str]]):
        self._input_ids = value

    @abstractmethod
    def _tokenize(self, dna_seq: str):
        pass

    @abstractmethod
    def compute_token_distributions(
        self, dna_seq: str, scale_factor: int, max_context_len: int
    ):
        pass

    @abstractmethod
    def _scale_fix_cdf(self, cdf, scale_factor: int):
        pass
