from transformers import AutoModelForCausalLM, AutoTokenizer


def get_tokenizer(repo_name: str) -> AutoTokenizer:
    """Loads a pre-trained tokenizer from the given repository."""
    tokenizer = AutoTokenizer.from_pretrained(f"vojtam/{repo_name}")
    tokenizer.pad_token = "[PAD]"
    tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids("[PAD]")
    return tokenizer


def get_model(repo_name: str, device: str) -> AutoModelForCausalLM:
    """Loads a pre-trained model from the given repository."""
    return AutoModelForCausalLM.from_pretrained(f"vojtam/{repo_name}").to(device)
