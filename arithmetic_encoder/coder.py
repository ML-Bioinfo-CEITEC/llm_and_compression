from collections import deque
from typing import Dict, List, Tuple, Union, Deque
from tqdm import tqdm


class Coder:
    def __init__(self, probability_model: "SymbolFrequencyTable", state_bits: int = 16):
        self.prob_model = probability_model
        self.state_bits = (
            state_bits  # The number of bits we use to represent low and high
        )
        self.max_range = (
            1 << state_bits
        )  # The maximum range during coding which is 2^state_bits -> for 8 state_bits 1000000
        self.top_bit = self.max_range >> 1

        self.state_mask = (
            self.max_range - 1
        )  # this is the maximum value that can be stored in self.state bits -> for 8 state bits: 01111111
        self.encoded_result: List[int] = []
        self.low: int = 0  # 0000...0000
        self.high: int = self.state_mask  # the interval is half-opened [low, high)
        # => the maximum value we can store in high is 0111...111 which is 1 if we imagine infinite trailing 1s

        self.underflow_counter: int = 0
        self.encoded: Deque[int] = deque()
        self.code: int = 0

    def process_symbol(
        self,
        total_frequency: int,
        symbol_frequency_low: int,
        symbol_frequency_high: int,
        is_encoding: bool = True,
    ) -> None:
        """Process a single symbol encoding or decoding."""
        new_range = (self.high + 1) - self.low

        low = self.low
        self.low = low + symbol_frequency_low * new_range // total_frequency
        self.high = low + symbol_frequency_high * new_range // total_frequency - 1

        # see _handle_shift_state for explanation of this condition
        print(f"before_shift_low: {bin(self.low)}")
        print(f"before_shift_high: {bin(self.high)}")
        msb_bit = self.max_range >> 1
        while ((self.low ^ self.high) & msb_bit) == 0:
            self._handle_shift_state(is_encoding)

        # see _handle_underflow_state for explanation of this condition
        while (self.low & (~self.high) & (self.max_range >> 2)) != 0:
            self._handle_underflow_state(is_encoding)

    def _handle_shift_state(self, is_encoding: bool):
        """
        we are checking if MSB of low and high are the same
        if they are the same, they form a common prefix which will never change
        we can shift those bits out (to the left) to free up the state space
        shifting the common prefix out is important to maintain precision (we need available state bits)
        """
        if is_encoding:
            low_msb = self.low >> (self.state_bits - 1)  # get the MSB bit
            self.encoded_result.append(low_msb)  # push the MSB bit into output
            # push underflow_counter copies of the opposite bit
            for _ in range(self.underflow_counter):
                self.encoded_result.append(low_msb ^ 1)
            self.underflow_counter = 0
        else:
            encoded_bit = self.encoded.popleft() if len(self.encoded) else 0
            self.code = ((self.code << 1) & self.state_mask) | encoded_bit
        # new low gets shifted 0 to the end
        #  new high gets shifted 1 to the end to keep it the maximum possible below the true high (high + 1)
        self.low = (self.low << 1) & self.state_mask
        self.high = ((self.high << 1) & self.state_mask) | 1

    def _handle_underflow_state(self, is_encoding: bool):
        """
        This function handles the situation when the most significant bit (MSB) of 'low' is 0 and the MSB of 'high' is 1,
        while the second bit from the left of 'low' is 1 and the second bit of 'high' is 0.
        This condition indicates that 'low' and 'high' are getting too close to each other
        in the middle of the range, which may lead to arithmetic underflow.

        Example:
            If low  = 0.0111110101 and
               high = 0.1000001011
            We can remove 5 bits as follows:

            low:  0111110101
                  &
            ~high 0111110100
                = 0111110100
                  &
                  0100000000
                = 0100000000 != 0

        For more information, see:
        https://encode.su/threads/1621-Arithmetic-Coding-Underflow-problem
        """
        if is_encoding:
            self.underflow_counter += 1
        else:
            print(f"encoded: {self.encoded}")
            encoded_bit = self.encoded.popleft() if len(self.encoded) else 0
            print(f"encoded_bit: {encoded_bit}")
            old_code = self.code
            self.code &= self.max_range >> 1
            self.code |= ((old_code << 1) & (self.state_mask >> 1)) | encoded_bit
            print(f"shift_code: {self.code}")

        self.low = (
            self.low << 1
        ) ^ self.top_bit  # shift left and set first bit of low to 0
        # flip top bit to 0, move 1 to top, flip top 1 to zero, shift in 1 from right
        self.high = ((self.high ^ self.top_bit) << 1) | self.top_bit | 1

    def encode(self, data, static=False) -> List[int]:
        total_freq = self.prob_model.get_total()
        for symbol in tqdm(data, desc="Compressing..."):
            symbol_freq_low = self.prob_model.get_low(symbol)
            symbol_freq_high = self.prob_model.get_high(symbol)
            self.process_symbol(total_freq, symbol_freq_low, symbol_freq_high)
            if not static:
                self.prob_model.update_table(symbol)
        self.encoded_result.append(1)
        return self.encoded_result

    def decode(self, encoded: List[int], encoded_len: int, static: bool = False):
        self.low: int = 0
        self.high: int = self.state_mask
        self.encoded = deque(encoded)
        for _ in range(self.state_bits):
            encoded_bit = self.encoded.popleft() if len(self.encoded) else 0
            self.code = self.code << 1 | encoded_bit
        result = []
        for _ in tqdm(range(encoded_len), desc="Decompressing..."):
            symbol = self._decode_symbol()
            if not static:
                self.prob_model.update_table(symbol)
            result.append(symbol)
        return result

    def _decode_symbol(self):
        total_freq = self.prob_model.get_total()
        current_range = self.high - self.low + 1
        print("=======================================")
        print(f"low: {self.low}, high: {self.high}")
        print(f"range: {current_range}")
        print(f"code: {self.code}")
        target = (((self.code - self.low) + 1) * total_freq - 1) // current_range
        print(f"target: {target}")

        #  Find the symbol with the largest low smaller than target
        next_symbol = self.prob_model.find_correct_interval(target)

        print(f"next_symbol: {next_symbol}")
        print("=======================================")
        symbol_low = self.prob_model.get_low(next_symbol)
        symbol_high = self.prob_model.get_high(next_symbol)

        self.process_symbol(total_freq, symbol_low, symbol_high, False)

        return next_symbol


class SymbolFrequencyTable:
    def __init__(
        self,
        symbols: List[Union[int, str]],
        freq: Union[None, List[int]] = None,
        probs: Union[None, List[float]] = None,
        scale_factor: int = 4096,
    ):
        self.symbols = symbols
        self.num_symbols = len(symbols)
        self.scale_factor = scale_factor
        self.freq: Dict[Union[int, str], int] = {}
        self.prob: Dict[Union[int, str], float] = {}
        self.cdf: Dict[Union[int, str], Tuple[int, int]] = {}
        self.total: int = 0

        if probs is not None:
            self._init_from_probs(probs)
        elif freq is not None:
            self._init_from_freq(freq)
        else:
            self._init_uniform()

        self.total = sum(self.freq.values())

    def _init_uniform(self) -> None:
        self.freq = {symbol: 1 for symbol in self.symbols}
        self.prob = {symbol: 1 / self.num_symbols for symbol in self.symbols}
        self.cdf = self.update_cdf()

    def _init_from_freq(self, freq: List[int]) -> None:
        """Initialize the table from frequencies."""
        self.freq = dict(zip(self.symbols, freq))
        self.total = sum(self.freq.values())
        self.prob = {symbol: freq / self.total for symbol, freq in self.freq.items()}

    def _init_from_probs(self, probs: List[float]) -> None:
        """Initialize the table from probabilities."""
        self.prob = dict(zip(self.symbols, probs))
        self.freq = {
            symbol: round(self.scale_factor * prob)
            for symbol, prob in self.prob.items()
        }
        cdf = {}
        cumsum = 0
        for symbol, freq in self.freq.items():
            cdf[symbol] = (cumsum, cumsum + freq)
            cumsum += freq
        self.cdf = cdf

    def get_total(self):
        return self.total

    def get_low(self, symbol):
        return self.cdf[symbol][0]

    def get_high(self, symbol):
        return self.cdf[symbol][1]

    def update_table(self, symbol):
        self.freq[symbol] = self.freq.get(symbol, 0) + 1
        self.total += 1
        self.prob = {symbol: freq / self.total for symbol, freq in self.freq.items()}
        self.cdf = self.update_cdf()

    def update_cdf(self) -> Dict[Union[int, str], Tuple[int, int]]:
        """Create an integer-scaled cummulative distribution function from a probability dist. and scaling factor

        Returns
        -------
        Dict[int, Range]
            A dictionary mapping the token IDs (integers) to their half-open Range of [low, high) corresponding to the scaled probability of the token
        """
        cdf = {}
        prev_prob = 0
        scaled_freq = {
            symbol: round(self.scale_factor * prob)
            for symbol, prob in self.prob.items()
        }
        for token, prop in scaled_freq.items():
            if prop == 0:
                """
                necessary to handle the situation where due to scaling and rounding of almost zero probabilities, we get tokens
                with cdf where low == high. This goes against AE's invariant that zero probability symbols are not allowed in the frequency table.
                Making sure that the scaled integer interval's width is at least one for all tokens could make the algorithm slightly less efficient
                but this efficiency is offset by the algorithm quickly adapting to the true source distribution.
                """
                prop += 1
            cdf[token] = (prev_prob, prev_prob + prop)
            prev_prob += prop
        print(self.prob)
        return cdf

    def find_correct_interval(self, target: int):
        symbols = list(self.cdf.keys())
        ranges = list(self.cdf.values())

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
        return self.cdf[symbol]


if __name__ == "__main__":
    freq_table = SymbolFrequencyTable(["A", "B", "C"], probs=[1 / 3, 1 / 3, 1 / 3])
    coder = Coder(freq_table)
    input_data = "AAAAAAAAAAAAAAAAAAAAAAAAABBBBBBAAAAAAAAAAAAAAAAAABBBBCCCC"
    res = coder.encode(input_data, True)
    print("".join(map(str, res)))
    decoded = coder.decode(res, len(input_data), True)
    print("".join(decoded))
    assert input_data == "".join(decoded)
