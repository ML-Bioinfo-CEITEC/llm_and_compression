import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_tokenizer(repo_name: str, add_pad_token: bool = True) -> AutoTokenizer:
    """Loads a pre-trained tokenizer from the given repository."""
    tokenizer = AutoTokenizer.from_pretrained(f"{repo_name}", trust_remote_code=True)
    if add_pad_token:
        tokenizer.pad_token = "[PAD]"
        tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids("[PAD]")
    return tokenizer


def get_model(
    repo_name: str,
    device: str,
    eval: bool = True,
    compile: bool = False,
    bfloat16: bool = True,
) -> AutoModelForCausalLM:
    """Loads a pre-trained model from the given repository."""
    model = AutoModelForCausalLM.from_pretrained(
        f"{repo_name}", trust_remote_code=True
    ).to(device)
    if eval:
        model.eval()
    if compile:
        model = torch.compile(model, mode="max-autotune")
    if bfloat16:
        model = model.to(torch.bfloat16)
    return model


def get_hg_dna_dataset(repo: str = "simecek/Human_DNA_v0", split: str = "train"):
    """Loads the Human DNA dataset and removes "N" characters from sequences."""
    dataset = load_dataset(repo, split=split)

    def remove_N(row):
        row["Seq"] = row["Seq"].replace("N", "")
        return row

    dataset = dataset.map(remove_N).filter(lambda example: len(example["Seq"]) > 0)
    return dataset
