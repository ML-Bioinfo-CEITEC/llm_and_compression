from transformers import PreTrainedTokenizer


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