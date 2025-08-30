import unittest

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.GPTProbabilityModel import (
    GPTProbabilityModel,
)
from llm_and_compression.utils.hub import get_model, get_tokenizer

HF_REPO = "vojtam/DNAGPT2_128"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class TestLLMCoder(unittest.TestCase):
    def setUp(self):
        self.model: AutoModelForCausalLM = get_model(HF_REPO, DEVICE)
        self.tokenizer: AutoTokenizer = get_tokenizer(HF_REPO)

    def tearDown(self):
        pass


class TestDNAEncoding(TestLLMCoder):
    def test_ACGT(self):
        seq = "ACGT" * 10
        llm_prob_model = GPTProbabilityModel(self.model, self.tokenizer, DEVICE)

        uncompressed_len = llm_prob_model.compute_token_distributions(seq)

        coder = Coder(llm_prob_model, reset_model_after_finish=True)
        compressed_bits = coder.encode()
        decompressed = coder.decode(compressed_bits, uncompressed_len)
        self.assertEqual(decompressed, llm_prob_model.input_ids)
        self.assertEqual(self.tokenizer.decode(decompressed), seq)
