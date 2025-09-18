import datetime as dt
import gzip
from pathlib import Path

import fire
import polars as pl
import torch
from cdgpt.model import CDGPT
from cdgpt.tokenizer import SentencePieceTokenizer

from llm_and_compression.arithmetic_encoder.BaselineProbabilityModel import (
    BaselineProbabilityModel,
)
from llm_and_compression.arithmetic_encoder.CDGPTProbabilityModel import (
    CDGPTProbabilityModel,
)
from llm_and_compression.arithmetic_encoder.coder import Coder
from llm_and_compression.arithmetic_encoder.compress import compress
from llm_and_compression.arithmetic_encoder.HyenaProbabilityModel import (
    HyenaProbabilityModel,
)
from llm_and_compression.arithmetic_encoder.megaDNAProbabilityModel import (
    megaDNAProbabilityModel,
)
from llm_and_compression.tokenizers.FixedVocabTokenizer import FixedVocabTokenizer
from llm_and_compression.utils.hub import get_model, get_tokenizer
from llm_and_compression.utils.io import read_fasta, write_stats
from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)
from llm_and_compression.utils.sequence_complexity import (
    compute_information_content,
    seq_complexity,
    seq_entropy,
)

"""
USAGE:
uv run compress_fasta.py ../../data/human_chr20.fasta ../../results/human.csv --run_name chr20 --method LLM --hf_model_repo vojtam/DNAGPT2_128

"""


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")


def get_stats(num_compressed_bits: int, dna_seq: str):
    comp_percentage = compression_percentage(num_compressed_bits, dna_seq)
    bpb = bits_per_base(num_compressed_bits, len(dna_seq))
    complexity = seq_complexity(dna_seq)
    entropy = seq_entropy(dna_seq)

    return {
        "comp_percentage": comp_percentage,
        "bpb": bpb,
        "complexity": complexity,
        "entropy": entropy,
    }


def nonN_blocks(seq: str):
    blocks = []
    i, L = 0, len(seq)
    while i < L:
        # skip Ns
        if seq[i] in "Nn":
            i += 1
            continue
        j = i
        while j < L and seq[j] not in "Nn":
            j += 1
        blocks.append((i, j))  # [start,end) in ORIGINAL coords
        i = j
    return blocks


def compute_inf_content_blocks(
    dna_seq: str,
    chrom: str,
    model,
    tokenizer,
    device,
) -> pl.DataFrame:
    dfs = []
    for start, end in nonN_blocks(dna_seq):
        print(f"start: {start} | end: {end}")
        subseq = dna_seq[start:end]  # contains no 'N'

        _, llm_prob_model = compress(subseq, model, tokenizer, device)
        df = compute_information_content(llm_prob_model, chrom)
        # shift to original reference coordinates
        df = df.with_columns(
            pl.col("start") + start,
            pl.col("end") + start,
        )
        dfs.append(df)
    return (
        pl.concat(dfs, how="vertical")
        if dfs
        else pl.DataFrame({"chrom": [], "start": [], "end": [], "value": []})
    )


def compress_gzip(dna_seq: str, output_table_path: str | Path, run_name: str):
    dna_seq_bytes = dna_seq.encode("ascii")

    print("-> Compressing the sequence")
    compressed = gzip.compress(dna_seq_bytes, compresslevel=9)  # compressed bytes

    compressed_size_bits = len(compressed) * 8
    print(compressed_size_bits)
    print("-> computing statistics")

    stats = get_stats(compressed_size_bits, dna_seq)

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "timestamp": dt.datetime.now(),
            "method": "gzip",
            "model": "gzip",
            "len_raw": len(dna_seq),
            "n_tokens": 0,
            "seq_complexity": stats["complexity"],
            "seq_entropy": stats["entropy"],
            "bpb": stats["bpb"],
            "compression_percentage": stats["comp_percentage"],
        }
    )
    print(f"-> writing encoding statistics into {output_table_path}")
    write_stats(run_df, Path(output_table_path))


@torch.inference_mode()
def compress_cdgpt(
    dna_seq: str,
    output_table_path: str | Path,
    run_name: str,
    model_path=Path("../../../results/models/cdgpt/CD-GPT-1b.pth"),
    tokenizer_path=Path("../../../results/models/cdgpt/tokenizer.model"),
):
    tokenizer = SentencePieceTokenizer(tokenizer_path.as_posix())
    state = torch.load(model_path, map_location=DEVICE)

    model = CDGPT(tokenizer.vocab_size, pad_id=tokenizer.pad_id).to(DEVICE)

    model.load_state_dict(state["model"], strict=True)

    model.eval()

    llm_prob_model = CDGPTProbabilityModel(model, tokenizer, DEVICE)

    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)
    compressed_bits = llm_prob_model.encode_chunked(
        dna_seq, coder, scale_factor=2**17, max_context_len=1024, stride=256
    )

    # compressed_bits = coder.encode()
    # decompressed = coder.decode(compressed_bits, uncompressed_len)
    # decompressed = [int(tok_id) for tok_id in decompressed]
    # decompressed_seq = tokenizer.decode(decompressed)

    # assert dna_seq == decompressed_seq
    comp_percentage = compression_percentage(len(compressed_bits), dna_seq)
    bpb = bits_per_base(len(compressed_bits), len(dna_seq))
    # complexity = seq_complexity(dna_seq)
    # entropy = seq_entropy(dna_seq)
    complexity = None
    entropy = None

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "timestamp": dt.datetime.now(),
            "method": "CD-GPT",
            "model": model_path.name,
            "len_raw": len(dna_seq),
            "n_tokens": len(llm_prob_model.input_ids),
            "seq_complexity": complexity,
            "seq_entropy": entropy,
            "bpb": bpb,
            "compression_percentage": comp_percentage,
        }
    )
    if output_table_path:
        print(f"-> writing encoding statistics into {output_table_path}")
        write_stats(run_df, Path(output_table_path))
    print(run_df)
    return run_df


def compress_hyena(
    dna_seq: str,
    output_table_path: str | Path,
    run_name: str,
    repo_name: str = "LongSafari/hyenadna-medium-160k-seqlen-hf",
):
    tokenizer = get_tokenizer(repo_name, True)
    model = get_model(repo_name, DEVICE, bfloat16=True)

    llm_prob_model = HyenaProbabilityModel(model, tokenizer, DEVICE)
    uncompressed_len = llm_prob_model.compute_token_distributions_fast(
        dna_seq, stride=2**16, max_context_len=2**17
    )

    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)

    compressed_bits = coder.encode()
    # decompressed = coder.decode(compressed_bits, uncompressed_len)
    # decompressed = [int(tok_id) for tok_id in decompressed]
    # decompressed_seq = tokenizer.decode(decompressed)

    # assert dna_seq == decompressed_seq
    comp_percentage = compression_percentage(len(compressed_bits), dna_seq)
    bpb = bits_per_base(len(compressed_bits), len(dna_seq))
    # complexity = seq_complexity(dna_seq)
    # entropy = seq_entropy(dna_seq)
    complexity = None
    entropy = None

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "timestamp": dt.datetime.now(),
            "method": "HyenaDNA",
            "model": repo_name,
            "len_raw": len(dna_seq),
            "n_tokens": uncompressed_len,
            "seq_complexity": complexity,
            "seq_entropy": entropy,
            "bpb": bpb,
            "compression_percentage": comp_percentage,
        }
    )
    if output_table_path:
        print(f"-> writing encoding statistics into {output_table_path}")
        write_stats(run_df, Path(output_table_path))
    print(run_df)
    return run_df


def compress_baseline(
    dna_seq: str,
    output_table_path: str | Path,
    run_name: str,
    tokenizer_repo_name: str = "vojtam/DNAGPT2_128",
):
    tokenizer = get_tokenizer(tokenizer_repo_name)
    prob_model = BaselineProbabilityModel(tokenizer)

    uncompressed_len = prob_model.compute_token_distributions(dna_seq)
    coder = Coder(prob_model, state_bits=64, reset_model_after_finish=True)

    compressed = coder.encode()
    # decompressed = coder.decode(compressed, uncompressed_len)
    # decompressed = [int(tok_id) for tok_id in decompressed]
    # decompressed_seq = tokenizer.decode(decompressed)

    # assert dna_seq == decompressed_seq
    comp_percentage = compression_percentage(len(compressed), dna_seq)
    bpb = bits_per_base(len(compressed), len(dna_seq))
    # complexity = seq_complexity(dna_seq)
    # entropy = seq_entropy(dna_seq)

    # complexity = seq_complexity(dna_seq)

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "timestamp": dt.datetime.now(),
            "method": "Baseline-Unigram",
            "tokenizer": tokenizer_repo_name,
            "len_raw": len(dna_seq),
            "n_tokens": uncompressed_len,
            # "seq_complexity": complexity,
            # "seq_entropy": entropy,
            "bpb": bpb,
            "compression_percentage": comp_percentage,
        }
    )
    if output_table_path:
        print(f"-> writing encoding statistics into {output_table_path}")
        write_stats(run_df, Path(output_table_path))
    print(run_df)
    return run_df


def compress_megaDNA(dna_seq: str, output_table_path: str | None, run_name: str):
    vocab = {"**": 0, "A": 1, "T": 2, "C": 3, "G": 4, "#": 5}

    tokenizer = FixedVocabTokenizer(vocab, 1024)
    model = torch.load(
        "/home/jovyan/diplomka/llm_and_compression/results/models/megaDNA_phage_145M.pt",
        map_location=torch.device(DEVICE),
        weights_only=False,
    )

    llm_prob_model = megaDNAProbabilityModel(model, tokenizer, DEVICE)

    print("Beginning to compute token distributions")

    coder = Coder(llm_prob_model, state_bits=64, reset_model_after_finish=True)
    compressed_bits = llm_prob_model.encode_chunked(
        dna_seq, coder, scale_factor=2**15, max_context_len=2**13, stride=2**10
    )

    comp_percentage = compression_percentage(len(compressed_bits), dna_seq)
    bpb = bits_per_base(len(compressed_bits), len(dna_seq))
    # complexity = seq_complexity(dna_seq)
    # entropy = seq_entropy(dna_seq)
    complexity = None
    entropy = None

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "timestamp": dt.datetime.now(),
            "method": "megaDNA",
            "model": "megaDNA_phage_145M.pt",
            "len_raw": len(dna_seq),
            "n_tokens": len(llm_prob_model.input_ids),
            "seq_complexity": complexity,
            "seq_entropy": entropy,
            "bpb": bpb,
            "compression_percentage": comp_percentage,
        }
    )

    print(run_df)
    if output_table_path:
        print(f"-> writing encoding statistics into {output_table_path}")
        write_stats(run_df, Path(output_table_path))
    return run_df


def compress_GPT(
    dna_seq: str,
    output_table_path: str | None,
    run_name: str,
    hf_model_repo: str,
    information_content_output_path: Path | None = None,
):
    model = get_model(hf_model_repo, DEVICE)
    tokenizer = get_tokenizer(hf_model_repo)
    uncompressed_len = len(tokenizer.encode(dna_seq))

    compressed_bits, llm_prob_model = compress(
        dna_seq, model, tokenizer, DEVICE, decompress=False
    )

    stats = get_stats(len(compressed_bits), dna_seq)

    if information_content_output_path:
        inf_content_df = compute_information_content(llm_prob_model, run_name)
        inf_content_df.write_csv(
            information_content_output_path, separator="\t", include_header=False
        )

    run_df = pl.DataFrame(
        {
            "name": run_name,
            "timestamp": dt.datetime.now(),
            "method": "GPT",
            "model": hf_model_repo,
            "len_raw": len(dna_seq),
            "n_tokens": uncompressed_len,
            "seq_complexity": stats["complexity"],
            "seq_entropy": stats["entropy"],
            "bpb": stats["bpb"],
            "compression_percentage": stats["comp_percentage"],
        }
    )
    print(run_df)
    if output_table_path:
        print(f"-> writing encoding statistics into {output_table_path}")
        write_stats(run_df, Path(output_table_path))
    return run_df


def compress_fasta(
    fasta_path: str,
    output_table_path: str | None = None,
    run_name: str | None = None,
    method: str = "LLM",
    use_fasta_header: bool = False,
    hf_model_repo: str | None = None,
    information_content_path: str | None = None,
) -> None:
    dna_seq, header = read_fasta(
        Path(fasta_path), keep_N=bool(information_content_path)
    )

    if (use_fasta_header or run_name is None) and header is not None:
        name = header.replace(" ", "_")
    else:
        name = run_name

    if method == "GPT":
        if not hf_model_repo:
            raise ValueError(
                "no huggingface repo string was supplied. For compression with LLM, HF model is needed"
            )
        if information_content_path:
            result_df = compute_inf_content_blocks(
                dna_seq,
                name,
                get_model(hf_model_repo, DEVICE),
                get_tokenizer(hf_model_repo),
                DEVICE,
            )
            print(result_df)
            result_df.write_csv(
                information_content_path, include_header=False, separator="\t"
            )
        else:
            compress_GPT(dna_seq, output_table_path, name, hf_model_repo)
    elif method == "gzip":
        compress_gzip(dna_seq, output_table_path, name)
    elif method == "hyena":
        compress_hyena(dna_seq, output_table_path, name)
    elif method == "megaDNA":
        compress_megaDNA(dna_seq, output_table_path, name)
    elif method == "baseline":
        compress_baseline(dna_seq, output_table_path, name)
    elif method == "cdgpt":
        compress_cdgpt(dna_seq, output_table_path, run_name)


if __name__ == "__main__":
    fire.Fire(compress_fasta)
