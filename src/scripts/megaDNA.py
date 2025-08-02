import torch
from transformers import PreTrainedTokenizer

from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.megaDNAProbabilityModel import (
    megaDNAProbabilityModel,
)
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)


class FixedVocabTokenizer(PreTrainedTokenizer):
    def __init__(self, vocab: dict, max_len: int = None):
        self._token_ids = vocab
        self.pad_token_id = 0
        self.ids_to_tokens_map = {tok_id: token for token, tok_id in vocab.items()}
        self._id_tokens = {v: k for k, v in vocab.items()}
        super().__init__(max_len=max_len)

    def _tokenize(self, text: str, **kwargs):
        return list(text)

    def _convert_token_to_id(self, token: str) -> int:
        return self._token_ids.get(token, self.unk_token_id)

    def _convert_id_to_token(self, index: int) -> str:
        return self._id_tokens.get(index, self.unk_token)

    def decode(self, token_ids):
        return "".join([self.ids_to_tokens_map[tok_id] for tok_id in token_ids])

    @property
    def vocab_size(self) -> int:
        return len(self._token_ids)

    def get_vocab(self) -> dict:
        return self._token_ids.copy()


vocab = {"**": 0, "A": 1, "T": 2, "C": 3, "G": 4, "#": 5}

tokenizer = FixedVocabTokenizer(vocab, 1024)


dna_seq = "ACGTGCTGACGT" * 15
hf_model_repo = "lingxusb/megaDNA_updated"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = torch.load(
    "megaDNA_phage_145M.pt", map_location=torch.device(DEVICE), weights_only=False
)

llm_prob_model = megaDNAProbabilityModel(model, tokenizer, DEVICE)

uncompressed_len = len(tokenizer.encode(dna_seq))

input_ids = tokenizer.encode(dna_seq)
llm_prob_model.compute_token_distributions(dna_seq, max_context_len=256)

coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

compressed = coder.encode()
decompressed = coder.decode(compressed, uncompressed_len)
decompressed = [int(tok_id) for tok_id in decompressed]
decompressed_seq = tokenizer.decode(decompressed)

assert dna_seq == decompressed_seq
comp_percentage = compression_percentage(len(compressed), dna_seq)
bpb = bits_per_base(len(compressed), len(dna_seq))
