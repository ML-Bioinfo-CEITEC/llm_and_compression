from pathlib import Path

import fire
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    pre_tokenizers,
    processors,
    trainers,
)

"""
This is how I run the script (putting this here in case I forget how to pass list of arguments to Fire)

uv run train_gpt2_bpe_tokenizer.py --path_to_save tokenizers/DNABERT2_data_tokenizer_1024.json --vocab_size 1024 --train_files "['DNA_data/dnabert_data/parts/train_00.txt','DNA_data/dnabert_data/parts/train_01.txt']"
"""


def train_dna_gpt2_tokenizer(
    path_to_save: Path,
    vocab_size: int,
    train_files: list[str],
    special_tokens: list[str] = ["<|endoftext|>", "[PAD]"],
):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )

    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=special_tokens)

    print(f"Checking if files exist: {[Path(file).exists() for file in train_files]}")
    print(f"Train files: {train_files}")
    print(f"Number of train files: {len(train_files)}")

    tokenizer.train(list(map(str, train_files)), trainer=trainer)
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    tokenizer.decoder = decoders.ByteLevel()

    test_seq = "ACGTTTGGAGCGTAGGTCCGTA"
    encoding = tokenizer.encode(test_seq)
    assert tokenizer.decode(encoding.ids) == test_seq
    assert len(tokenizer.get_vocab()) == vocab_size

    tokenizer.save(str(path_to_save))
    return tokenizer


if __name__ == "__main__":
    fire.Fire(train_dna_gpt2_tokenizer)
