import shutil
from pathlib import Path

import fire
import safetensors
import torch
from huggingface_hub import HfApi
from safetensors.torch import save_file

from gpt2.model import GPT, GPTConfig

api = HfApi()


SAFETENSORS_FILENAME = "model.safetensors"


def convert_to_safetensors(model: GPT, output_dir: Path) -> Path:
    output_dir.mkdir(exist_ok=True)
    safetensors_path = output_dir / SAFETENSORS_FILENAME
    model.save_pretrained(output_dir)

    tensors = {}
    with safetensors.safe_open(safetensors_path, framework="pt") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            if "weight" in key and "transformer.h" in key and len(tensor.shape) == 2:
                tensors[key] = tensor.T.contiguous()
            else:
                tensors[key] = tensor

    save_file(tensors, safetensors_path, metadata={"format": "pt"})
    return safetensors_path


def load_checkpoint(checkpoint_path: str | Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    config = GPTConfig()
    model = GPT(config)

    state_dict = checkpoint["model"]
    success = model.load_state_dict(state_dict)

    if str(success) != "<All keys matched successfully>":
        raise ValueError("Failed to load model state dict")
    return model


def copy_tokenizer(tokenizer_path: str, hf_model_path: str | Path):
    tok_path = Path(tokenizer_path)
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")

    tok_dest_path = Path(hf_model_path) / "tokenizer.json"
    shutil.copy(tok_path, tok_dest_path)


def upload_checkpoint(checkpoint_path: str | Path, repo: str, tokenizer_path: str):
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    if not repo or "/" not in repo:
        raise ValueError(f"Invalid repository name: {repo}")

    model = load_checkpoint(checkpoint_path)

    HF_weights_dir_path = Path("HF_weights")

    convert_to_safetensors(model, HF_weights_dir_path)

    copy_tokenizer(tokenizer_path, HF_weights_dir_path)

    if not api.repo_exists(repo):
        try:
            api.create_repo(repo, repo_type="model")
        except Exception as e:
            raise RuntimeError(f"Failed to create repository: {e}")

    for file in HF_weights_dir_path.iterdir():
        try:
            api.upload_file(
                path_or_fileobj=file,
                path_in_repo=file.name,
                repo_id=repo,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to upload {file.name}: {e}")


if __name__ == "__main__":
    fire.Fire(upload_checkpoint)
