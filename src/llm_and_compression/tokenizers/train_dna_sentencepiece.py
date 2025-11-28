from pathlib import Path

import fire
import sentencepiece as spm
from huggingface_hub import HfApi
from transformers import AutoTokenizer
from transformers.convert_slow_tokenizer import GPT2Converter, SentencePieceExtractor

api = HfApi()

"""
Example usage:

uv run train_dna_sentencepiece.py --path_to_save_prefix tokenizers/dna_sp_tokenizer_1024 \
    --vocab_size 1024 --train_files "['../../../data/dnabert_data/parts/train_00.txt', '../../../data/dnabert_data/parts/train_01.txt']"
"""


def convert_sentencepiece_to_tokenizers(
    sp_model_path: str, path_to_save: str, hf_repo: str | None
):
    extractor = SentencePieceExtractor(sp_model_path)
    vocab, merges = extractor.extract()

    checkpoint = "vojtam/gengpt2_1024_medium"
    old_tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    gpt2_conv = GPT2Converter(old_tokenizer)
    converted_tokenizer = gpt2_conv.converted(vocab, merges)
    converted_tokenizer.add_special_tokens(["<unk>", "<|endoftext|>", "[PAD]"])
    converted_tokenizer.save(path_to_save)

    if hf_repo:
        if not api.repo_exists(hf_repo):
            try:
                print("Creating HuggingFace repository")
                api.create_repo(hf_repo, repo_type="model")
            except Exception as e:
                raise RuntimeError(f"Failed to create repository: {e}")
        try:
            print(
                f"uploading file {path_to_save} as tokenizer.json to the repo: {hf_repo}"
            )
            api.upload_file(
                path_or_fileobj=path_to_save,
                repo_id=hf_repo,
                path_in_repo="tokenizer.json",
            )
        except Exception as e:
            raise RuntimeError(f"Failed to upload {path_to_save}: {e}")


def train_dna_sentencepiece_tokenizer(
    path_to_save_prefix: Path,
    vocab_size: int,
    train_files: list[str],
    convert_to_tokenizers: bool = True,
    hf_repo: str | None = None,
    model_type: str = "bpe",  # Can be 'bpe', 'unigram', 'char', 'word'
    special_tokens: list[str] = ["<|endoftext|>"],
):
    # SentencePiece requires a single string of input files separated by commas
    train_data = ",".join(map(str, train_files))

    spm.SentencePieceTrainer.Train(
        input=train_data,
        model_prefix=path_to_save_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        pad_id=1,  # Make [PAD] token have ID 1
        bos_id=-1,  # Disable <s>
        eos_id=-1,  # Disable </s>
        pad_piece="[PAD]",
        input_sentence_size=2**19,
        byte_fallback=False,
        shuffle_input_sentence=True,
        user_defined_symbols=special_tokens,  # Add custom special tokens
    )

    if convert_to_tokenizers:
        model_path = path_to_save_prefix + ".model"
        json_path = path_to_save_prefix + ".json"
        convert_sentencepiece_to_tokenizers(model_path, json_path, hf_repo)


if __name__ == "__main__":
    fire.Fire(train_dna_sentencepiece_tokenizer)
