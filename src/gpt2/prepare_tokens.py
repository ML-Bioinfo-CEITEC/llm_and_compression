import multiprocessing as mp
import os
from pathlib import Path

import fire
import numpy as np
from tokenizers import Tokenizer
from tqdm import tqdm
from transformers import GPT2TokenizerFast

"""
uv run prepare_tokens.py --split train --dir_to_save token_shards/dnabert_data_shards/1024 --name_prefix dnabert --data_file_path DNA_data/dnabert_data/train_shuffled.txt --tokenizer_config_path tokenizers/sentencepiece/dna_sp_tokenizer_1024.json
uv run prepare_tokens.py --split val --dir_to_save token_shards/dnabert_data_shards/1024 --name_prefix dnabert --data_file_path DNA_data/dnabert_data/dev.txt --tokenizer_config_path tokenizers/sentencepiece/dna_sp_tokenizer_1024.json
"""

shard_size = int(1e8)  # 100M tokens per shard


def read_doc_text(doc_path: Path):
    """Read the text from a file"""
    with open(doc_path, "r") as f:
        text = f.read()
    return text


def write_datafile(filename, tokens_np):
    """Write the tokens to a file in binary format"""
    np.save(filename, tokens_np)


def create_tokenizer_from_config(tokenizer_config_path: Path):
    new_tokenizer = Tokenizer.from_file(str(tokenizer_config_path))
    tokenizer = GPT2TokenizerFast(tokenizer_object=new_tokenizer)
    return tokenizer


def tokenize_chunk(args):
    """Tokenize a chunk of text and return the tokens as a numpy array"""
    text_chunk, tokenizer_config_path = args
    tokenizer = create_tokenizer_from_config(tokenizer_config_path)
    tokens_np = np.array(tokenizer.encode(text_chunk))
    assert (0 <= tokens_np).all() and (tokens_np < 2**16).all(), (
        "token dictionary too large for uint16"
    )
    return tokens_np.astype(np.uint16)


# Attribution: adapted from https://github.com/karpathy/build-nanogpt
def prepare_tokens(
    split: str,
    dir_to_save: str | Path,
    name_prefix: str,
    data_file_path: str | Path,
    tokenizer_config_path: str | Path,
):
    """Prepare tokens from a text file and save them in shards"""
    nprocs = max(1, os.cpu_count() // 2)

    os.makedirs(dir_to_save, exist_ok=True)
    all_text = read_doc_text(Path(data_file_path))

    text_chunk_size = 1000000
    text_chunks = [
        all_text[i : i + text_chunk_size]
        for i in range(0, len(all_text), text_chunk_size)
    ]
    print(f"total number of text chunks: {len(text_chunks)}")

    total = 0
    with mp.Pool(nprocs) as pool:
        shard_index = 0
        all_tokens_np = np.empty((shard_size), dtype=np.uint16)
        token_count = 0
        progress_bar = None
        args_list = [(chunk, tokenizer_config_path) for chunk in text_chunks]

        for tokens in pool.imap(tokenize_chunk, args_list, chunksize=32):
            if token_count + len(tokens) < shard_size:
                all_tokens_np[token_count : token_count + len(tokens)] = tokens
                token_count += len(tokens)

                if progress_bar is None:
                    progress_bar = tqdm(
                        total=shard_size, unit="tokens", desc=f"Shard {shard_index}"
                    )
                progress_bar.update(len(tokens))
            else:
                filename = dir_to_save / Path(
                    f"{name_prefix}_{split}_{shard_index:06d}"
                )
                remainder = shard_size - token_count
                progress_bar.update(remainder)
                all_tokens_np[token_count : token_count + remainder] = tokens[
                    :remainder
                ]
                total += len(all_tokens_np)
                write_datafile(filename, all_tokens_np)
                shard_index += 1
                progress_bar = None

                all_tokens_np[0 : len(tokens) - remainder] = tokens[remainder:]
                token_count = len(tokens) - remainder

    if token_count != 0:
        filename = dir_to_save / Path(f"{name_prefix}_{split}_{shard_index:06d}")
        write_datafile(filename, all_tokens_np[:token_count])
        total += len(all_tokens_np[:token_count])
    print("Finished")
    print(total)


if __name__ == "__main__":
    fire.Fire(prepare_tokens)
