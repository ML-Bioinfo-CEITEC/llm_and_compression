from pathlib import Path

import fire
import sentencepiece as spm

# from tokenizers import SentencePieceBPETokenizer

"""
Example usage:

uv run train_dna_sentencepiece.py --path_to_save tokenizers/dna_sp_tokenizer_1024.json \
    --vocab_size 1024 --train_files "['DNA_data/dnabert_data/parts/train_00.txt', 'DNA_data/dnabert_data/parts/train_01.txt']"
"""


# def train_dna_sentencepiece_tokenizer(
#     path_to_save: Path,
#     vocab_size: int,
#     train_files: list[str],
#     special_tokens: list[str] = ["<|endoftext|>", "[PAD]"],
# ):
#     dataset: list[str] = []

#     print(f"Checking if files exist: {[Path(file).exists() for file in train_files]}")
#     print(f"Number of train files: {len(train_files)}")

#     for file_path in train_files:
#         print(f"Reading file: {file_path}")
#         with open(file_path, "r") as f_in:
#             dataset.extend(f_in.readlines())

#     def get_training_corpus(batch_size=1024):
#         for i in range(0, len(dataset), batch_size):
#             yield dataset[i : i + batch_size]

#     tokenizer = SentencePieceBPETokenizer()
#     tokenizer.train_from_iterator(
#         get_training_corpus(),
#         vocab_size=vocab_size,
#         min_frequency=5,
#         show_progress=True,
#         special_tokens=special_tokens,
#         limit_alphabet=500,
#     )

#     test_seq = "ACGTTTGGAGCGTAGGTCCGTA"
#     encoding = tokenizer.encode(test_seq)
#     assert tokenizer.decode(encoding.ids) == test_seq
#     assert len(tokenizer.get_vocab()) == vocab_size

#     tokenizer.save(str(path_to_save))
#     return tokenizer


def train_dna_sentencepiece_tokenizer(
    path_to_save: Path,
    vocab_size: int,
    train_files: list[str],
    model_type: str = "bpe",  # Can be 'bpe', 'unigram', 'char', 'word'
    special_tokens: list[str] = ["<|endoftext|>"],
):
    # SentencePiece requires a single string of input files separated by commas
    train_data = ",".join(map(str, train_files))

    sp_model_prefix = str(path_to_save).replace(".json", "")

    spm.SentencePieceTrainer.Train(
        input=train_data,
        model_prefix=sp_model_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        pad_id=1,  # Make [PAD] token have ID 1
        bos_id=-1,  # Disable <s>
        eos_id=-1,  # Disable </s>
        input_sentence_size=2**18,
        byte_fallback=False,
        shuffle_input_sentence=True,
        user_defined_symbols=special_tokens,  # Add custom special tokens
    )

    # sp = spm.SentencePieceProcessor()
    # sp.load(f"{sp_model_prefix}.model")


if __name__ == "__main__":
    fire.Fire(train_dna_sentencepiece_tokenizer)
