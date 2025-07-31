from abc import abstractmethod
from typing import List, Union

import numpy as np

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

    def is_strictly_increasing(self, arr):
        """
        Check if each element in the array is at least 1 greater than the previous element.

        Parameters:
        arr (numpy.ndarray): The input array to check.

        Returns:
        bool: True if the condition is satisfied, False otherwise.
        """
        if len(arr) <= 1:
            return True

        diffs = np.diff(arr)
        return np.all(diffs >= 1)

    def _scale_fix_cdf(self, cdf, scale_factor=35000):
        """
        Why do we need this function?
        1) In our implementation of arithmetic encoding, the probability of
        a symbol is given as an interval <cdf[symbol - 1], cdf[symbol]> and for
        implementation reasons, the algorithm works with integers rather than floats.
        Since the LLM outputs float probabilities, we need to obtain CDF by running cumsum and
        to scale them by a number large enough that we retain most of the distribution.
        For lots of tokens, the CDF values will be quite small - very close to zero.
        So ideally we would scale them by the magnitude of the smallest probability.
        But this would just make some of those numbers necessarily huge.
        => there needs to be a compromise.

        2) If we scale a really small value e.g. 9e-08 by 50000 and round it
        to the nearest integer, we would get 0. Additionally, by rounding small scaled numbers we lose precision
        and therefore, some intervals would collapse to cdf[symbol - 1] == cdf[symbol].
        Which effectively means P(symbol) = 0.

        But this is against the invariant of arithmetic encoding that a probability of a symbol must be > 0.

        So what we do is that we make sure that for those symbols, we artificially make those intervals be at least one
        so that we get a strictly increasing CDF. Again, by all those shenanigans, we lose some precision
        but empirically, it does not seem to matter much since we retain the probability of likely tokens.
        => the scaled distribution is very close to the original one

        """
        scaled = np.round(cdf * scale_factor).astype(int)

        scaled[0] = max(scaled[0], 1)

        # Use np.maximum.accumulate to ensure monotonicity
        scaled = np.maximum.accumulate(scaled)

        # Adjust for the +1 requirement using np.diff and cumulative sum
        diff = np.diff(scaled, prepend=0)
        mask = diff == 0
        adjustments = np.cumsum(mask)
        result = scaled + adjustments
        result = np.uint16(result)

        assert self.is_strictly_increasing(result), (
            "CDF needs to be strictly increasing"
        )
        return result
