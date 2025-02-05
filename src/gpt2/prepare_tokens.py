import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tqdm import tqdm
from transformers import GPT2TokenizerFast

VOCAB_SIZE = 1024
split = "validation"

dir_to_save = Path("GRCh38.p14_token_shards") / f"{VOCAB_SIZE}"
train_data_path = Path("DNA_data/GRCh38.p14.fna.line.train")
validation_data_path = Path("DNA_data/GRCh38.p14.fna.line.validation")
tokenizer_config_path = Path(f"./tokenizers/GRCh38.p14_tokenizer_{VOCAB_SIZE}.json")

os.makedirs(dir_to_save, exist_ok=True)

shard_size = int(1e8)  # 100M tokens per shard

print(f"creating tokenizer from {str(tokenizer_config_path)}")
new_tokenizer = Tokenizer.from_file(str(tokenizer_config_path))
tokenizer = GPT2TokenizerFast(tokenizer_object=new_tokenizer)


def read_doc_text(doc_path: Path):
    with open(doc_path, "r") as f:
        text = f.read()
    return text


def tokenize_chunk(text_chunk: str):
    tokens_np = np.array(tokenizer.encode(text_chunk))
    assert (0 <= tokens_np).all() and (tokens_np < 2**16).all(), (
        "token dictionary too large for uint16"
    )
    tokens_np_uint16 = tokens_np.astype(np.uint16)
    return tokens_np_uint16


def write_datafile(filename, tokens_np):
    np.save(filename, tokens_np)


nprocs = max(1, os.cpu_count() // 2)

if split == "train":
    all_text = read_doc_text(train_data_path)
else:
    all_text = read_doc_text(validation_data_path)

text_chunk_size = 1000000
text_chunks = [
    all_text[i : i + text_chunk_size] for i in range(0, len(all_text), text_chunk_size)
]
print(f"total number of text chunks: {len(text_chunks)}")

with mp.Pool(nprocs) as pool:
    shard_index = 0
    all_tokens_np = np.empty((shard_size), dtype=np.uint16)
    token_count = 0
    progress_bar = None
    for tokens in pool.imap(tokenize_chunk, text_chunks, chunksize=16):
        if token_count + len(tokens) < shard_size:
            all_tokens_np[token_count : token_count + len(tokens)] = tokens
            token_count += len(tokens)

            if progress_bar is None:
                progress_bar = tqdm(
                    total=shard_size, unit="tokens", desc=f"Shard {shard_index}"
                )
            progress_bar.update(len(tokens))
        else:
            filename = dir_to_save / Path(f"GRCh38.p14_{split}_{shard_index:06d}")
            remainder = shard_size - token_count
            progress_bar.update(remainder)
            all_tokens_np[token_count : token_count + remainder] = tokens[:remainder]
            write_datafile(filename, all_tokens_np)
            shard_index += 1
            progress_bar = None

            all_tokens_np[0 : len(tokens) - remainder] = tokens[remainder:]
            token_count = len(tokens) - remainder

if token_count != 0:
    filename = dir_to_save / Path(f"GRCh38.p14_{split}_{shard_index:06d}")
    write_datafile(filename, all_tokens_np[:token_count])
