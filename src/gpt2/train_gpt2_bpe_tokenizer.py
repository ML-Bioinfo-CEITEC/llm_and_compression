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


def train_dna_gpt2_tokenizer(
    path_to_save: Path,
    vocab_size: int,
    train_files: str | list[Path] | list[str] = [
        Path("DNA_data") / "GRCh38.p14.fna.line.train"
    ],
    special_tokens: list[str] = ["<|endoftext|>", "[PAD]"],
):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )

    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=special_tokens)

    print(Path(train_files).exists())
    if isinstance(train_files, str):
        tokenizer.train([train_files], trainer=trainer)
    else:
        tokenizer.train(list(map(str, train_files)), trainer=trainer)
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    tokenizer.decoder = decoders.ByteLevel()

    test_seq = "ACGTTTGGAGCGTAGGTCCGTA"
    encoding = tokenizer.encode(test_seq)
    assert tokenizer.decode(encoding.ids) == test_seq
    assert len(tokenizer.get_vocab()) == vocab_size

    tokenizer.save(str(path_to_save))
    return tokenizer


data_dir = Path("DNA_data")
val_filename = "GRCh38.p14.fna.line.valid"
train_filename = "GRCh38.p14.fna.line.train"

val_file_path = data_dir / val_filename
train_file_path = data_dir / val_filename

# train_dna_gpt2_tokenizer(
#     [train_file_path], Path("tokenizers/GRCh38.p14_tokenizer_8192.json"), 8192
# )


if __name__ == "__main__":
    fire.Fire(train_dna_gpt2_tokenizer)
