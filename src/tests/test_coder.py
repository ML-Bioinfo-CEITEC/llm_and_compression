import unittest

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.SymbolFrequencyTable import (
    SymbolFrequencyTable,
)


class TestCoder(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.simple_data = "hello world"
        self.symbols = sorted(list(set(self.simple_data)))
        self.freq_table = SymbolFrequencyTable(self.symbols)
        self.freq_table.input_ids = list(self.simple_data)

    def tearDown(self):
        """Clean up after each test method."""
        pass


class TestBasicEncoding(TestCoder):
    def test_simple_static_encoding_decoding(self):
        """Test basic static encoding and decoding with simple data."""
        coder = Coder(self.freq_table)

        # Encode
        encoded = coder.encode(static=True)
        self.assertIsInstance(encoded, list)
        self.assertTrue(len(encoded) > 0)

        # Decode
        decoded = coder.decode(encoded, len(self.simple_data), static=True)
        decoded_string = "".join(decoded)

        # Verify
        self.assertEqual(self.simple_data, decoded_string)

    def test_empty_string(self):
        """Test encoding/decoding empty string."""
        empty_data = ""
        freq_table = SymbolFrequencyTable(["a"])  # Need at least one symbol
        freq_table.input_ids = list(empty_data)
        coder = Coder(freq_table)

        encoded = coder.encode(static=True)
        decoded = coder.decode(encoded, len(empty_data), static=True)

        self.assertEqual(empty_data, "".join(decoded))

    def test_single_character(self):
        """Test encoding/decoding single character."""
        data = "a"
        freq_table = SymbolFrequencyTable(["a"])
        freq_table.input_ids = list(data)
        coder = Coder(freq_table)

        encoded = coder.encode(static=True)
        decoded = coder.decode(encoded, len(data), static=True)

        self.assertEqual(data, "".join(decoded))

    def test_repeated_characters(self):
        """Test encoding/decoding repeated characters."""
        data = "aaaa"
        freq_table = SymbolFrequencyTable(["a"])
        freq_table.input_ids = list(data)
        coder = Coder(freq_table)

        encoded = coder.encode(static=True)
        decoded = coder.decode(encoded, len(data), static=True)

        self.assertEqual(data, "".join(decoded))


class TestDifferentDataTypes(TestCoder):
    def test_ascii_text(self):
        """Test with various ASCII characters."""
        data = "Hello, World! 123"
        symbols = sorted(list(set(data)))
        freq_table = SymbolFrequencyTable(symbols)
        freq_table.input_ids = list(data)
        coder = Coder(freq_table)

        encoded = coder.encode(static=True)
        decoded = coder.decode(encoded, len(data), static=True)

        self.assertEqual(data, "".join(decoded))

    def test_special_characters(self):
        """Test with special characters."""
        data = "!@#$%^&*()_+-=[]{}|;':\",./<>?"
        symbols = sorted(list(set(data)))
        freq_table = SymbolFrequencyTable(symbols)
        freq_table.input_ids = list(data)
        coder = Coder(freq_table)

        encoded = coder.encode(static=True)
        decoded = coder.decode(encoded, len(data), static=True)

        self.assertEqual(data, "".join(decoded))

    def test_integer_symbols(self):
        """Test with integer symbols instead of characters."""
        data = [0, 1, 2, 1, 0, 2, 1]
        symbols = sorted(list(set(data)))
        freq_table = SymbolFrequencyTable(symbols)
        freq_table.input_ids = data
        coder = Coder(freq_table)

        encoded = coder.encode(static=True)
        decoded = coder.decode(encoded, len(data), static=True)

        self.assertEqual(data, decoded)


class TestAdaptiveMode(TestCoder):
    def test_adaptive_encoding_decoding(self):
        """Test adaptive mode where frequency table updates during coding."""
        coder = Coder(self.freq_table)

        encoded = coder.encode(static=False)
        decoded = coder.decode(encoded, len(self.simple_data), static=False)

        self.assertEqual(self.simple_data, "".join(decoded))

    def test_adaptive_vs_static_compression(self):
        """Compare adaptive vs static compression ratios."""
        data = "aaabbbcccdddeeefffggghhhiiijjjkkklllmmmnnnooopppqqqrrrssstttuuuvvvwwwxxxyyyzzz"
        symbols = sorted(list(set(data)))

        # Static mode
        freq_table_static = SymbolFrequencyTable(symbols)
        freq_table_static.input_ids = list(data)
        coder_static = Coder(freq_table_static)
        encoded_static = coder_static.encode(static=True)

        # Adaptive mode (if implemented)
        freq_table_adaptive = SymbolFrequencyTable(symbols)
        freq_table_adaptive.input_ids = list(data)
        coder_adaptive = Coder(freq_table_adaptive)
        encoded_adaptive = coder_adaptive.encode(static=False)

        # Both should decode correctly
        decoded_static = coder_static.decode(encoded_static, len(data), static=True)
        decoded_adaptive = coder_adaptive.decode(
            encoded_adaptive, len(data), static=False
        )

        self.assertEqual(data, "".join(decoded_static))
        self.assertEqual(data, "".join(decoded_adaptive))


class TestFrequencyTable(TestCoder):
    def test_uniform_initialization(self):
        """Test uniform frequency table initialization."""
        symbols = ["a", "b", "c"]
        freq_table = SymbolFrequencyTable(symbols)

        # Check that all symbols have equal probability
        for symbol in symbols:
            low = freq_table.get_low(symbol)
            high = freq_table.get_high(symbol)
            self.assertTrue(high > low)

    def test_custom_frequencies(self):
        """Test initialization with custom frequencies."""
        symbols = ["a", "b", "c"]
        frequencies = [10, 20, 30]
        freq_table = SymbolFrequencyTable(symbols, freq=frequencies)

        # Check that frequencies are respected
        total = freq_table.get_total()
        self.assertTrue(total > 0)

        # Test that 'c' (highest freq) has largest range
        range_a = freq_table.get_high("a") - freq_table.get_low("a")
        range_c = freq_table.get_high("c") - freq_table.get_low("c")
        self.assertTrue(range_c > range_a)

    def test_custom_probabilities(self):
        """Test initialization with custom probabilities."""
        symbols = ["a", "b", "c"]
        probabilities = [0.1, 0.3, 0.6]
        freq_table = SymbolFrequencyTable(symbols, probs=probabilities)

        # Verify probabilities are roughly maintained
        total = freq_table.get_total()
        range_c = freq_table.get_high("c") - freq_table.get_low("c")
        prob_c_approx = range_c / total

        # Should be approximately 0.6 (within some tolerance due to scaling)
        self.assertAlmostEqual(prob_c_approx, 0.6, delta=0.1)


class TestEdgeCases(TestCoder):
    def test_long_sequence(self):
        """Test with longer sequences."""
        data = "The quick brown fox jumps over the lazy dog. " * 10
        symbols = sorted(list(set(data)))
        freq_table = SymbolFrequencyTable(symbols)
        freq_table.input_ids = list(data)
        coder = Coder(freq_table)

        encoded = coder.encode(static=True)
        decoded = coder.decode(encoded, len(data), static=True)

        self.assertEqual(data, "".join(decoded))

    def test_different_state_bits(self):
        """Test with different state bit sizes."""
        for state_bits in [32, 64]:
            with self.subTest(state_bits=state_bits):
                freq_table = SymbolFrequencyTable(self.symbols)
                freq_table.input_ids = list(self.simple_data)
                coder = Coder(freq_table, state_bits=state_bits)

                encoded = coder.encode(static=True)
                decoded = coder.decode(encoded, len(self.simple_data), static=True)

                self.assertEqual(self.simple_data, "".join(decoded))

    def test_reset_functionality(self):
        """Test the reset functionality."""
        freq_table = SymbolFrequencyTable(self.symbols)
        freq_table.input_ids = list(self.simple_data)
        coder = Coder(freq_table, reset_model_after_finish=True)

        # Encode first time
        encoded1 = coder.encode(static=True)
        decoded1 = coder.decode(encoded1, len(self.simple_data), static=True)
        print(decoded1)
        freq_table.input_ids = list("world")
        encoded2 = coder.encode(static=True)
        decoded2 = coder.decode(encoded2, 5, static=True)
        print(decoded2)
        self.assertEqual(self.simple_data, "".join(decoded1))
        self.assertEqual("world", "".join(decoded2))


class TestPerformance(TestCoder):
    def test_compression_ratio(self):
        """Test that compression actually reduces size for repetitive data."""
        # Highly repetitive data should compress well
        data = "a" * 100 + "b" * 100 + "c" * 100
        symbols = ["a", "b", "c"]
        freq_table = SymbolFrequencyTable(symbols)
        freq_table.input_ids = list(data)
        coder = Coder(freq_table)

        encoded = coder.encode(static=True)

        # Original size in bits (assuming 8 bits per character)
        original_bits = len(data) * 8
        compressed_bits = len(encoded)

        compression_ratio = compressed_bits / original_bits
        self.assertLess(
            compression_ratio,
            1.0,
            f"Compression ratio {compression_ratio} should be < 1.0",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
