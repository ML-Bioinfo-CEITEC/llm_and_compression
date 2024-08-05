class Coder:
    def __init__(self, state_bits = 32):
        self.state_bits = state_bits # The number of bits we use to represent low and high
        self.max_range = 1 << state_bits # The maximum range during coding which is 2^state_bits -> for 8 state_bits 1000000
        self.state_mask = self.max_range - 1 # this is the maximum value that can be stored in self.state bits -> for 8 state bits: 01111111

        self.low = 0 # 0000...0000
        self.high = self.state_mask # the interval is half-opened [low, high)
        # => the maximum value we can store in high is 0111...111 which is 1 if we imagine infinite trailing 1s

        self.underflow_counter = 0

    def encode(self, input_data, symbol_freq_table):
        for symbol in input_data:
            range = (self.high + 1) - self.low
            total_freq = symbol_freq_table.get_total()
            self.low = self.low + (range * symbol_freq_table[symbol])

            # we are checking if MSB of low and high are the same
            # if they are the same, they form a common prefix which will never change
            # we can shift those bits out (to the left) to free up the state space
            while ((self.low ^ self.high) & self.max_range >> 1) == 0:
                low_msb = self.low >> (self.state_bits - 1) # get the MSB bit
                print(low_msb) # TODO: sent to output
                # TODO: write out underflow bits
                self.low = self.low << 1 # new low gets shifted 0 to to the end
                self.high = (self.high << 1) | 1 # new high gets shifted 1 to the end to keep it the maximum possible below the true high (high + 1)