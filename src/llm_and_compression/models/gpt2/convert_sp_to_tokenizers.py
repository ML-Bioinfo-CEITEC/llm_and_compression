import fire
from huggingface_hub import HfApi
from transformers import AutoTokenizer
from transformers.convert_slow_tokenizer import GPT2Converter, SentencePieceExtractor

api = HfApi()


"""
uv run convert_sp_to_tokenizers.py --sp_model_path tokenizers/sentencepiece/dna_sp_tokenizer_2048.model --path_to_save tokenizers/sentencepiece/dna_sp_tokenizer_2048.json --hf_repo "vojtam/DNAGPT2_2048"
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


if __name__ == "__main__":
    fire.Fire(convert_sentencepiece_to_tokenizers)
