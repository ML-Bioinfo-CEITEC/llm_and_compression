import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns
from matplotlib.ticker import ScalarFormatter

plt.style.use("seaborn-v0_8-whitegrid")
df = pl.read_csv("results/tokenizer_avg_token_len_chm13_chr20.csv")

f, ax = plt.subplots(figsize=(10, 6.5))

sns.lineplot(
    df,
    x="vocab_size",
    y="avg_bytes_per_token",
    color="#B20C15",
    linewidth=2.5,
    marker=None,
    ax=ax,
)

# Then overlay just the markers
sns.scatterplot(
    df,
    x="vocab_size",
    y="avg_bytes_per_token",
    color="#F03D2D",
    s=80,  # marker size
    edgecolor="black",  # optional outline
    ax=ax,
    zorder=3,  # keep markers above line
)
ax.grid(True, which="major", ls="--", lw=0.7, alpha=0.6)
ax.grid(True, which="minor", ls=":", lw=0.5, alpha=0.3)

ax.set_xscale("log", base=2)
vocab_sizes = df["vocab_size"].to_list()
ax.set_xticks(vocab_sizes)
# -------------------------------------------------------------

ax.xaxis.set_major_formatter(ScalarFormatter())
plt.tight_layout(pad=1.5)


plt.xticks(rotation=45, ha="right")

ax.set_xlabel("Vocabulary Size (log2 scale)", fontsize=13)
ax.set_ylabel("Average Bytes per Token", fontsize=13)
ax.set_title(
    "Scaling of Average Token Length with Vocabulary Size",
    fontdict={"fontweight": 550},
    fontsize=16,
    pad=15,
)

ax.grid(True, which="both", ls="--")

plt.tight_layout()
plt.show()


plt.savefig(
    "tokenizer_avg_token_len.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.1,
    facecolor="white",
)
