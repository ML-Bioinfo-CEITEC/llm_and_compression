from typing import Callable, List, Dict, Tuple, Union
import numpy as np


class LanguageModel:
    """model to be plugged into AECompressor"""

    def __init__(
        self,
        symbols: List[int],
        scale_factor,
        next_token_probs: Callable[[List[int]], Dict[int, float]],
    ):

        self.symbols = symbols
        self.num_symbols = len(symbols)
        self.freq: Dict[int, int] = {}
        self.prob: Dict[int, float] = {}
        self.next_token_probs = next_token_probs
        self.context = []
        self.freq_total: int = 0
        self.scale_factor = scale_factor
        self.cumulative_frequency: Dict[int, Tuple[int, int]] = {}

        self._init_uniform()

    def get_total(self):
        return self.cumulative_frequency[self.symbols[-1]][1]

    def get_low(self, symbol):
        return self.cumulative_frequency[symbol][0]

    def get_high(self, symbol):
        return self.cumulative_frequency[symbol][1]

    def update_table(self, token):
        self.freq[token] = self.freq.get(token, 0) + 1
        self.context.append(token)
        self.freq_total += 1
        if len(self.context) > 100:
            self.context = self.context[-100:]
        self.prob = self.next_token_probs(self.context)
        self.cumulative_frequency = self.update_cum_freq()

    def _init_uniform(self) -> None:
        self.freq = {symbol: 1 for symbol in self.symbols}
        self.prob = {symbol: 1 / self.num_symbols for symbol in self.symbols}
        self.cumulative_frequency = self.update_cum_freq()

    def entropy(self) -> float:
        """Computes the Shannon binary entropy of the sequence

        self.__freq is a Dict[int, int] with key being token id and value being the frequency over the input sequence

        Returns
        -------
        float
            Shannon entropy in bits
        """
        frequencies = np.array(list(self.freq.values()))
        N = sum(frequencies)
        probs = frequencies / N
        non_zero_probs = probs[probs > 0]
        entropy = -sum(non_zero_probs * (np.log2(non_zero_probs)))
        return entropy

    def update_cum_freq(self) -> Dict[int, Tuple[int, int]]:
        """Create an integer-scaled cummulative distribution function from a probability dist. and scaling factor

        Returns
        -------
        Dict[int, Range]
            A dictionary mapping the token IDs (integers) to their half-open Range of [low, high) corresponding to the scaled probability of the token
        """
        cumulative_frequency = {}
        prev_prob = 0
        scaled_freq = {
            symbol: round(self.scale_factor * prob)
            for symbol, prob in self.prob.items()
        }
        for token, prop in scaled_freq.items():
            if prop == 0:
                """
                necessary to handle the situation where due to scaling and rounding of almost zero probabilities, we get tokens
                with cumulative_frequency where low == high. This goes against AE's invariant that zero probability symbols are not allowed in the frequency table.
                Making sure that the scaled integer interval's width is at least one for all tokens could make the algorithm slightly less efficient
                but this efficiency is offset by the algorithm quickly adapting to the true source distribution.
                """
                prop += 1
            cumulative_frequency[token] = (prev_prob, prev_prob + prop)
            prev_prob += prop
        return cumulative_frequency

    def reset_state(self):
        self.context = []
        self.freq_total: int = 0
        self._init_uniform()

    def find_correct_interval(self, target: int):
        symbols = list(self.cumulative_frequency.keys())
        ranges = list(self.cumulative_frequency.values())

        left = 0
        right = len(ranges) - 1
        result = 0
        while left <= right:
            mid = (left + right) // 2
            low, high = ranges[mid]
            if low <= target:
                result = mid
                left = mid + 1
            else:
                right = mid - 1
        return symbols[result]

    def get_symbol_freq(self, symbol):
        return self.cumulative_frequency[symbol]
