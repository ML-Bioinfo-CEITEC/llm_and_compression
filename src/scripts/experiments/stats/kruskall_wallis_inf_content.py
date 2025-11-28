import polars as pl
import scikit_posthocs as sp
import scipy.stats as stats

sample_df = pl.read_csv("IC_sample.csv")
intron_values = sample_df.filter(pl.col("Annotation") == "Intron")["Value"].to_list()
exon_values = sample_df.filter(pl.col("Annotation") == "Exon")["Value"].to_list()
intergenic_values = sample_df.filter(pl.col("Annotation") == "Intergenic")[
    "Value"
].to_list()
repeats_values = sample_df.filter(pl.col("Annotation") == "Alu Repeats")[
    "Value"
].to_list()

H_stat, p_val = stats.kruskal(
    exon_values, intron_values, intergenic_values, repeats_values
)

if p_val < 0.05:
    df = sample_df.to_pandas()
    dunn_results = sp.posthoc_dunn(
        df, val_col="Value", group_col="Annotation", p_adjust="bonferroni"
    )
