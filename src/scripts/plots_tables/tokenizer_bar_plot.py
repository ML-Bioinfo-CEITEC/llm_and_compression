import polars as pl
from plotnine import (
    aes,
    element_blank,
    element_text,
    geom_col,
    geom_text,
    ggplot,
    labs,
    position_stack,
    scale_x_continuous,
    theme,
    theme_bw,
)

from llm_and_compression.utils.hub import get_tokenizer

tokenizer = get_tokenizer("vojtam/DNAGPT2_32")


def make_labeled_histogram(tokens: list, vocab_size: int):
    df = pl.DataFrame({"token": tokens})

    df = df.with_columns(pl.col("token").str.len_bytes().alias("len"))

    plot_df = (
        df.group_by("len")
        .agg(
            [
                pl.len().alias("count"),
                pl.col("token").sort().alias("token_list"),
            ]
        )
        .sort("len")
    )

    def vertical_stack(token_list):
        return "\n".join(token_list)

    plot_df = plot_df.with_columns(
        pl.col("token_list")
        .map_elements(vertical_stack, return_dtype=pl.String)
        .alias("label_text")
    )
    print(plot_df)

    plot = (
        ggplot(plot_df, aes(x="len", y="count"))
        + geom_col(fill="#900219", color="black", alpha=0.9, width=0.8)
        + geom_text(
            aes(label="label_text"),
            size=11,
            color="white",
            va="center",
            fontweight="bold",
            lineheight=1.6,
            position=position_stack(vjust=0.5),
        )
        + scale_x_continuous(breaks=range(0, 4 + 1, 1))
        + labs(
            title="Vocabulary Composition",
            x="Token Length",
            y="Number of Tokens",
            caption=f"Vocabulary size: {vocab_size}",
        )
        + theme_bw()
        + theme(
            text=element_text(size=12),
            panel_grid_major_x=element_blank(),
            panel_grid_minor_x=element_blank(),
        )
    )

    return plot


vocab_tokens = [
    "TTTT",
    "TG",
    "GAA",
    "TCA",
    "CAA",
    "AA",
    "TTA",
    "CTT",
    "TAA",
    "TA",
    "CTG",
    "C",
    "TGA",
    "CA",
    "TCC",
    "CC",
    "TT",
    "AAA",
    "GTT",
    "TC",
    "G",
    "GCA",
    "GA",
    "A",
    "GG",
    "GTG",
    "GC",
    "T",
]


p = make_labeled_histogram(vocab_tokens, 32)
p.save("results/figures_plots/DNAGPT2_32_tokenizer_vocab_composition.png", dpi=300)
p.show()
