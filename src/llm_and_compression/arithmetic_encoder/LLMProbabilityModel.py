from typing import Dict, List, Union

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_and_compression.arithmetic_encoder.ProbabilityModelAbstract import (
    ProbabilityModel,
)


def memory_usage():
    print(f"Allocated: {torch.cuda.memory_allocated() / 1e6:.2f} MB")
    print(f"Reserved: {torch.cuda.memory_reserved() / 1e6:.2f} MB")
    print(torch.cuda.memory_summary())


class LLMProbabilityModel(ProbabilityModel):
    """model to be plugged into AECompressor"""

    def __init__(
        self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, device: str
    ):
        self.model = model.to(device)
        self.uses_attention_mask = (
            "attention_mask" in self.model.forward.__code__.co_varnames
        )
        self.tokenizer = tokenizer
        self.device = device
        self.vocab_size = tokenizer.vocab_size
        self.symbols = list(range(self.vocab_size))
        self.num_symbols = len(self.symbols)
        self.freq: Dict[int, int] = {}
        self.context = []
        self.freq_total: int = 0
        self.cdfs = None
        self.input_ids = None
        self.offset_mapping = None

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

    @torch.no_grad()
    def _next_token_cdf(self, input_ids: List[int]) -> Dict[int, float]:
        """This function predicts probability distribution of the next token based on a list of previous tokens.

        Parameters
        ----------
        input_ids : List[int]
            List of token ids
        device : str, optional
            device to send the computations to, by default 'cuda'

        Returns
        -------
        Dict[int, float]
            dictionary specifying the probability distribution over token ids

        Examples
        --------
        >>> from transformers import AutoTokenizer, AutoModelForCausalLM
        >>> tokenizer = AutoTokenizer.from_pretrained("dnagpt/human_gpt2-v1")
        >>> model = GPT2LMHeadModel.from_pretrained("dnagpt/human_gpt2-v1")
        >>> dna = "AACGTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC"
        >>> input_ids = tokenizer.encode(dna, return_tensors='pt').tolist()[0]
        >>> cdf = next_token_probs(input_ids)
        """
        input_tensor = torch.tensor(input_ids).unsqueeze(0).to(self.device)

        outputs = self.model(input_tensor)
        logits = outputs.logits[:, -1, :]
        probs = torch.softmax(logits, dim=-1)
        probs_array = probs.cpu().numpy()[0]
        cdf = probs_array.cumsum()

        return cdf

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

    def _scale_cdf(self, cdf, scale_factor=35000):
        scaled = np.round(cdf * scale_factor).astype(int)
        if scaled[0] == 0:
            scaled[0] = 1
        for token, scaled_prob in enumerate(scaled):
            if token > 0 and scaled[token - 1] >= scaled_prob:
                scaled[token] = scaled[token - 1] + 1

        # pdf = []
        # for token, scaled_prob in enumerate(scaled):
        #     if token == 0:
        #         pdf.append(scaled_prob / scale_factor)
        #     else:
        #         pdf.append((scaled[token] - scaled[token - 1]) / scale_factor)
        # print(sum(pdf))

        return scaled

    def _precompute_cdfs(
        self,
        token_ids,
        scale_factor=35000,
        max_context_len=50,
    ):
        contexts = [
            token_ids[max(0, i - max_context_len) : i] for i in range(1, len(token_ids))
        ]
        start_cdf = self._scale_cdf(
            np.array([[1 / self.vocab_size for _ in range(self.vocab_size)]]).cumsum()
        )

        token_cdfs = [
            self._next_token_cdf(context)
            for context in tqdm(contexts, desc="token prediction: ")
        ]
        scaled_cdfs = [
            self._scale_cdf(cdf, scale_factor)
            for cdf in tqdm(token_cdfs, desc="scaling: ")
        ]
        # Stack the CDFs into a 2D numpy array
        cdfs_result = np.vstack([start_cdf] + scaled_cdfs)

        assert len(token_ids) == len(cdfs_result)
        return cdfs_result

    @torch.no_grad()
    def _next_token_cdf_batch(self, ids_batch, attention_masks=None):
        assert ids_batch is not None, "ids_batch cannot be None"
        batch = torch.tensor(ids_batch).to(self.device).int()
        masks = (
            torch.tensor(attention_masks, dtype=torch.uint8, device=self.device)
            if attention_masks is not None
            else None
        )

        forward_kwargs = {"input_ids": batch}
        if self.uses_attention_mask:
            if attention_masks is None:
                raise ValueError(
                    "Model requires attention_mask, but it was not provided."
                )
            forward_kwargs["attention_mask"] = torch.tensor(
                attention_masks, dtype=torch.long, device=self.device
            )
        print(forward_kwargs)
        with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
            outputs = self.model(**forward_kwargs)

        if masks is not None:
            last_non_pad_indices = masks.sum(dim=1) - 1
        else:
            last_non_pad_indices = torch.tensor([len(seq) - 1 for seq in ids_batch]).to(
                self.device
            )

        del batch
        if masks is not None:
            del masks
        torch.cuda.empty_cache()

        # Select logits for the last non-padded token of each sequence
        batch_size, seq_len, vocab_size = outputs.logits.shape

        logits = outputs.logits[torch.arange(batch_size), last_non_pad_indices].to(
            dtype=torch.float16
        )

        # This fix is due to HyenaDNA which has vocab_size = 12 but
        # adds some padding tokens to get 16 tokens for better tensor alignment on GPUs
        # but this meant that the distribution for the first token (uniform) would have 12 numbers (I don't want to hardcode it to 16 - I want to use tokenizer's vocab size)
        # but all the others would have 16 which is a mismatch for tensors
        # slicing off the logits for padding tokens should not hurt the distribution too much
        # because the model should learn to give them absolutely miniscule probabilities anyway.
        true_vocab_size = self.vocab_size
        logits = logits[:, :true_vocab_size]

        probs = torch.softmax(logits, dim=-1)
        probs_array = probs.cpu().numpy()
        cdf = probs_array.cumsum(axis=1)

        del outputs, logits, probs
        torch.cuda.empty_cache()

        return cdf

    def _tokenize(self, dna_seq: str):
        try:
            tokenizer_output = self.tokenizer(
                dna_seq, add_special_tokens=False, return_offsets_mapping=True
            )
            self.offset_mapping = tokenizer_output["offset_mapping"]
            self.input_ids = tokenizer_output["input_ids"]
        except NotImplementedError:
            # Fallback for tokenizers that don't support return_offsets_mapping (hyenaDNA)
            tokenizer_output = self.tokenizer(dna_seq, add_special_tokens=False)
            self.input_ids = tokenizer_output["input_ids"]

    def compute_distributions(
        self,
        dna_seq: str,
        scale_factor: int = 32767,
        batch_size: int = 32,
        max_context_len: int = 64,
    ):
        self._tokenize(dna_seq)

        self.cdfs = self._precompute_cdfs_batch(
            self.input_ids, scale_factor, batch_size, max_context_len
        )
        return len(self.input_ids)

    @torch.no_grad()
    def compute_distributions_kv(
        self,
        dna_seq: str,
        scale_factor: int = 32767,
        max_positions: int = 1024,
    ):
        """
        Computes token CDFs using KV cache with periodic resets.
        This version should be much faster than the batched sliding window (_precompute_cdfs_batch)
        with only a very small degradation in compression - when the kv cache resets, we are predicting context-free
        """
        self._tokenize(dna_seq)

        assert max_positions <= self.model.config.n_positions, (
            "max_positions is greater than the model's maximum"
        )
        all_scaled_cdfs = []

        uniform_prob = np.full(self.vocab_size, 1 / self.vocab_size, dtype=np.float32)
        uniform_cdf = uniform_prob.cumsum()
        start_cdf = self._scale_fix_cdf(uniform_cdf, scale_factor=scale_factor)
        all_scaled_cdfs.append(start_cdf)

        past_key_values = None
        current_length = 0
        with tqdm(total=len(self.input_ids), desc="Computing CDFs") as pbar:
            pbar.update(1)  # for the uniform cdf
            with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                i = 0
                while len(all_scaled_cdfs) < len(self.input_ids):
                    # Calculate chunk size, ensuring we don't exceed position embedding limit
                    remaining_budget = max_positions - current_length
                    remaining_tokens = len(self.input_ids) - i
                    chunk_size = min(remaining_budget, remaining_tokens)

                    if chunk_size <= 0:
                        # Reset KV cache when we hit the limit
                        past_key_values = None
                        current_length = 0
                        continue

                    chunk = torch.tensor(
                        [self.input_ids[i : i + chunk_size]], device=self.device
                    )

                    outputs = self.model(
                        input_ids=chunk,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = outputs.past_key_values
                    current_length += chunk_size

                    logits = outputs.logits.to(dtype=torch.float32)
                    probs = torch.softmax(logits, dim=-1)
                    cdfs = probs.cpu().numpy().cumsum(axis=-1)
                    scaled_cdfs = np.apply_along_axis(
                        self._scale_fix_cdf,
                        axis=1,
                        arr=cdfs[0],
                        scale_factor=scale_factor,
                    )
                    all_scaled_cdfs.extend(scaled_cdfs)

                    i += chunk_size
                    pbar.update(chunk_size)

        self.cdfs = np.array(
            all_scaled_cdfs[:-1], dtype=np.uint16
        )  # we are not interested in prediction beyond the very last token, so remove the last cdf
        assert len(self.cdfs) == len(self.input_ids), (
            f"CDF length {len(self.cdfs)} != input_ids length {len(self.input_ids)}"
        )
        return len(self.input_ids)

    def _precompute_cdfs_batch(
        self,
        token_ids,
        scale_factor: int,
        batch_size: int = 32,
        max_context_len: int = 1024,
    ):
        contexts = [
            token_ids[i - max_context_len : i] if i > max_context_len else token_ids[:i]
            for i in range(1, len(token_ids))
        ]
        # When we predict the first token, we don't have any previous context => the start cdf will be uniform
        start_cdf = self._scale_fix_cdf(
            np.array([[1 / self.vocab_size for _ in range(self.vocab_size)]]).cumsum(),
            scale_factor,
        )

        results = [start_cdf]
        for i in tqdm(range(0, len(token_ids), batch_size)):
            batch_contexts = contexts[i : i + batch_size]

            if not batch_contexts:
                continue

            assert self.tokenizer.pad_token_id is not None, (
                "Tokenizer has no padding token defined"
            )
            # Pad sequences in the batch

            longest_batch_context = max([len(context) for context in batch_contexts])
            padded_contexts = [
                context
                + [self.tokenizer.pad_token_id] * (longest_batch_context - len(context))
                for context in batch_contexts
            ]
            # prepare attention mask
            attention_mask = [
                [0 if token == self.tokenizer.pad_token_id else 1 for token in context]
                for context in padded_contexts
            ]
            assert attention_mask is not None, "attention mask cannot be None"
            assert padded_contexts is not None, "padded_contexts cannot be None"

            batch_cdfs = self._next_token_cdf_batch(padded_contexts, attention_mask)
            scaled_cdfs = np.apply_along_axis(
                self._scale_fix_cdf,
                1,
                batch_cdfs,
                scale_factor=scale_factor,
            )
            results.extend(scaled_cdfs)

            del batch_cdfs, scaled_cdfs
            torch.cuda.empty_cache()

        cdfs_result = np.array(results, dtype=np.uint16)
        return cdfs_result
