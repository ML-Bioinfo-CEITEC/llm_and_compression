import random
from pathlib import Path

import numpy as np
import polars as pl
import torch
from datasets import Dataset
from mizani.formatters import percent_format
from plotnine import (
    aes,
    after_stat,
    annotate,
    element_text,
    geom_histogram,
    geom_vline,
    ggplot,
    labs,
    scale_x_continuous,
    scale_y_continuous,
    theme,
)
from scipy.stats import entropy
from transformers import AutoTokenizer

from llm_and_compression.arithmetic_encoder.compress import compress
from llm_and_compression.utils.hub import get_model, get_tokenizer
from llm_and_compression.utils.io import read_fasta, write_stats
from llm_and_compression.utils.metrics import (
    bits_per_base,
    bytes_per_token,
    compression_percentage,
    compute_perplexity,
    tokenizer_compression_percentage_batch,
    tokenizer_compression_ratio,
    vocabulary_coverage,
)

device = "cuda" if torch.cuda.is_available() else "cpu"


def prepare_token_len_df(tokenizer: AutoTokenizer):
    """
    Creates a DataFrame with two columns: length and token
    shape: (len(tokenizer.vocab.items()), 2)
    e.g.
    ┌────────┬────────────┐
    │ length ┆ token      │
    │ ---    ┆ ---        │
    │ i64    ┆ str        │
    ╞════════╪════════════╡
    │ 7      ┆ CTCCCTC    │
    │ 6      ┆ CCGTGA     │
    │ 8      ┆ CCAACATT   │
    │ 7      ┆ CTGGCTA    │
    │ 7      ┆ GCTCTCA    │
    │ …      ┆ …          │
    │ 7      ┆ CTGGGGG    │
    │ 10     ┆ TTTTTAAAAA │
    │ 8      ┆ CCCACAAA   │
    │ 7      ┆ GGAACTT    │
    │ 7      ┆ TTAAAAA    │
    └────────┴────────────┘
    """
    special_tokens = tokenizer.all_special_tokens + ["<unk>"]
    vocab_without_special = {
        token: token_id
        for token, token_id in tokenizer.vocab.items()
        if token not in special_tokens
    }
    tokens_without_special = vocab_without_special.keys()
    token_lens = [len(token) for token in tokens_without_special]
    token_lens_df = pl.DataFrame(
        {"length": token_lens, "token": tokens_without_special}
    )

    return token_lens_df


def make_histogram(token_lens_df: pl.DataFrame, vocab_size: int):
    """
    Creates a plotnine histogram plot of the token lengths of a given tokenizer
    """
    max_token_len = token_lens_df.select(pl.max("length")).item()
    median_value = token_lens_df["length"].median()

    plot = (
        ggplot(token_lens_df, aes(x="length"))
        + geom_histogram(
            aes(y=after_stat("count / sum(count)")),
            binwidth=1,
            fill="DarkGoldenRod",
            color="black",
            alpha=0.8,
        )
        + scale_x_continuous(breaks=range(0, max_token_len + 1, 1))
        + scale_y_continuous(labels=percent_format())
        + geom_vline(
            xintercept=median_value,
            linetype="dashed",
            size=1.2,
            color="#0b3db8",
        )
        + annotate(
            "text",
            x=median_value + 0.5,
            y=0.5,
            label="Median",
            color="#0b3db8",
            size=12,
            ha="left",
        )
        + labs(
            title="Distribution of Token Lengths",
            x="Token Length",
            y="Percentage of Tokens",
            caption=f"Vocabulary size: {vocab_size}",
        )
        + theme(
            text=element_text(size=14),
            legend_position="top",
            plot_caption=element_text(size=10),
        )
    )

    return plot


def compute_tokenization_compression(tokenizer: AutoTokenizer, sequences: list[str]):
    res = tokenizer(sequences, padding=True, return_tensors="pt")

    seq_lens = torch.tensor([len(seq) for seq in sequences])
    tokens_needed = res["attention_mask"].sum(dim=1)
    per_seq_compression = tokenizer_compression_percentage_batch(
        seq_lens, len(tokenizer), tokens_needed
    )
    mean_compression = torch.mean(per_seq_compression, dim=0)
    return mean_compression.item()


def get_sequences(dataset: Dataset, n_sequences: int = 1000):
    """Returns a list of random sequences from the dataset."""
    random_seqs_i = random.choices(list(range(len(dataset))), k=n_sequences)
    return dataset[random_seqs_i]["Seq"]


def avg_bytes_per_token(tokenizer: AutoTokenizer, sequences: list[str]):
    """Computes the average number of bytes per token for a list of sequences."""
    results = [bytes_per_token(tokenizer, seq) for seq in sequences]
    mean = torch.tensor(results).mean(dim=0)
    return mean


def mean_token_entropy(tokenizer, sequences):
    """Computes the mean entropy of the tokens in the sequences."""
    tokens = [tokenizer.encode(seq, return_tensors="pt") for seq in sequences]
    counts_all = [
        tokens_tensor.unique(return_counts=True)[1] for tokens_tensor in tokens
    ]

    mean_H = (
        torch.tensor(([entropy(counts).item() for counts in counts_all])).mean().item()
    )
    return mean_H


def tokenizer_compression_test(report_path: Path, dna_seq: str, vocab_size: int):
    tokenizer = get_tokenizer(f"vojtam/DNAGPT2_{vocab_size}")
    tokens = tokenizer.encode(dna_seq)
    n_tokens = len(tokens)
    tokenizer_comp_ratio = tokenizer_compression_ratio(
        len(dna_seq), vocab_size, n_tokens
    )
    tokens_bits = np.log2(vocab_size).item() * n_tokens
    tokens_bpb = tokens_bits / len(dna_seq)
    results_df = pl.DataFrame(
        {
            "vocab_size": vocab_size,
            "len_raw": len(dna_seq),
            "n_tokens": n_tokens,
            "compression_ratio_percentage": tokenizer_comp_ratio,
            "bpb": tokens_bpb,
        }
    )
    print(results_df)

    write_stats(results_df, report_path)


def run_pipeline(
    report_path: Path,
    sequences: list[str],
    vocab_size: int,
    hist_save_path: str | Path | None = None,
):
    """Runs the entire pipeline for a given vocabulary size and saves the results."""
    print(f"vocab_size: {vocab_size}")
    tokenizer = get_tokenizer(f"vojtam/DNAGPT2_{vocab_size}")
    model = get_model(f"vojtam/DNAGPT2_{vocab_size}", device)

    token_lens_df = prepare_token_len_df(tokenizer)
    histogram = make_histogram(token_lens_df, vocab_size)

    # chr_20 = dataset.filter(lambda example: example["chromosome"] == "20")
    # chr_20_seq = "".join(chr_20["sequence"])

    tair1_path = Path(
        "../../../data/TAIR/raw/Arabidopsis_thaliana.TAIR10.dna.chromosome.1.fa"
    )
    tair1_seq, _ = read_fasta(tair1_path)

    mean_compression_percent = compute_tokenization_compression(tokenizer, sequences)
    compressed_bits, _ = compress(tair1_seq, model, tokenizer, device, 1024)
    ae_comp_percentage = compression_percentage(len(compressed_bits), tair1_seq)
    bpb = bits_per_base(len(compressed_bits), len(tair1_seq))
    perplexity = compute_perplexity(model, tair1_seq, tokenizer, device)

    b_per_token = avg_bytes_per_token(tokenizer, sequences)
    token_entropy = mean_token_entropy(tokenizer, sequences)
    vocab_coverage = vocabulary_coverage(tokenizer, sequences)

    if hist_save_path:
        histogram.save(filename=hist_save_path, dpi=200)

    results_df = pl.DataFrame(
        {
            "vocab_size": vocab_size,
            "mean_tokenizer_compression_%": mean_compression_percent,
            "tair1_ae_compression_%": ae_comp_percentage,
            "tair1_bpb": bpb,
            "tair1_perplexity": perplexity,
            "avg_bytes_per_token": b_per_token,
            "mean_token_entropy": token_entropy,
            "n_sequences": len(sequences),
            "vocab_coverage": vocab_coverage,
        }
    )

    write_stats(results_df, Path(report_path))
    return histogram


sizes = [2**exponent for exponent in range(4, 14, 1)]  # 16 up to 8192
# dataset = get_hg_dna_dataset()
# sequences = get_sequences(dataset)

# random.seed = 42


# results_dir = Path("../../../results")
# list(
#     map(
#         lambda size: run_pipeline(
#             results_dir / "tokenizers_report_new.csv",
#             sequences,
#             size,
#             f"{results_dir.as_posix()}/tokenizer_histogram_{size}.png",
#         ),
#         sizes,
#     )
# )


t2t_path = Path("data/chm13v2.0.fa.gz")
tair1_path = Path(
    "../../../data/TAIR/raw/Arabidopsis_thaliana.TAIR10.dna.chromosome.1.fa"
)

tair1_seq, _ = read_fasta(tair1_path)
human_chr20_seq, _ = read_fasta("../../../data/hg38/chr20.fa.gz")
myxococcus_seq, _ = read_fasta(
    "../../../data/Myxococcus/GCF_006636215.1_ASM663621v1_genomic.fna"
)
seqs = [
    # {"name": "TAIR1", "seq": tair1_seq},
    # {"name": "human_chr20", "seq": human_chr20_seq},
    {"name": "Myxococcus", "seq": myxococcus_seq},
]

for seq in seqs:
    report_path = Path(f"../../../results/tokenizers_report_{seq['name']}.csv")
    for size in sizes:
        print(size)
        print(report_path)
        tokenizer_compression_test(report_path, seq["seq"], size)
