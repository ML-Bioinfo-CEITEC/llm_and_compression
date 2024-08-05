class Coder:
    def __init__(self, state_bits=32):
        self.state_bits = state_bits  # The number of bits we use to represent low and high
        self.max_range = 1 << state_bits  # The maximum range during coding which is 2^state_bits -> for 8 state_bits 1000000
        self.state_mask = self.max_range - 1  # this is the maximum value that can be stored in self.state bits -> for 8 state bits: 01111111

        self.low = 0  # 0000...0000
        self.high = self.state_mask  # the interval is half-opened [low, high)
        # => the maximum value we can store in high is 0111...111 which is 1 if we imagine infinite trailing 1s

        self.underflow_counter = 0
        self.top_bit = self.max_range >> 1

    def process_symbol(self, symbol, total_frequency, symbol_frequency_low, symbol_frequency_high):

        new_range = (self.high + 1) - self.low
        self.low = self.low + (new_range * symbol_frequency_low) // total_frequency
        self.high = self.low + (new_range * symbol_frequency_high) // total_frequency - 1

        # we are checking if MSB of low and high are the same
        # if they are the same, they form a common prefix which will never change
        # we can shift those bits out (to the left) to free up the state space
        # shifting the common prefix out is important to maintain precision (we need available state bits)
        while ((self.low ^ self.high) & self.max_range >> 1) == 0:
            low_msb = self.low >> (self.state_bits - 1)  # get the MSB bit
            yield low_msb
            self.output_underflow_bits(low_msb)
            self.low = (self.low << 1) & self.state_mask  # new low gets shifted 0 to the end
            # new high gets shifted 1 to the end to keep it the maximum possible below the true high (high + 1)
            self.high = ((self.high << 1) | 1) & self.state_mask

        # we are checking if the msb of low is 0 and msb of high is 1 and
        # second bit from left of low is 1 and second bit of high is 0 -> arithmetic underflow
        # = low and high are getting too close to each other in the middle of the range
        # e.g. low = 0.0111110101 and high = 0.1000001011 -> we can remove 5 bits
        #  low: 0111110101
        #       &
        # ~high 0111110100
        #     = 0111110100
        #       &
        #       0100000000
        #     = 0100000000 != 0
        # see https://encode.su/threads/1621-Arithmetic-Coding-Underflow-problem
        while (self.low & (~self.high) & (self.max_range >> 2)) != 0:
            self.low = (self.low << 1) ^ self.top_bit  # shift left and set first bit of low to 0
            # flip top bit to 0, move 1 to top, flip top 1 to zero, shift in 1 from right
            self.high = ((self.high ^ self.top_bit) << 1) | self.top_bit | 1
            self.underflow_counter += 1

    def output_underflow_bits(self, bit):
        for _ in range(self.underflow_counter):
            yield bit ^ 1
        self.underflow_counter = 0


    def encode(self, input_data, symbol_freq_table):
        total_freq = symbol_freq_table.get_total()  # TODO: implement the symbol_freq_table class
        encoded_bits = []
        for symbol in input_data:
            symbol_freq_low, symbol_freq_high = symbol_freq_table.get_symbol_freq(symbol)
            encoded = self.process_symbol(symbol, total_freq, symbol_freq_low, symbol_freq_high)
            encoded_bits.extend(encoded)

        encoded_bits.extend(self.flush())
        return encoded_bits

    def decode(self, symbol_freq_table):
