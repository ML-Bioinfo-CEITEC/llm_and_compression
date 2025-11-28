library(tidyr)
library(dplyr)
library()

sample_df <- read.csv("IC_features.csv")

exon_summary <- summary(dplyr::filter(sample_df, Annotation=="Exon")$Value)
exon_summary["feature"] <- "Exon"
intron_summary  <- summary(dplyr::filter(sample_df, Annotation=="Intron")$Value)
intron_summary["feature"] <- "Intron"
intergenic_summary <-  summary(dplyr::filter(sample_df, Annotation=="Intergenic")$Value)
intergenic_summary["feature"] <- "Intergenic"
repeats_summary <-  summary(dplyr::filter(sample_df, Annotation=="Alu Repeats")$Value)
repeats_summary["feature"] <- "Alu Repeats"

summaries <- dplyr::bind_rows(list(exon_summary, intron_summary, intergenic_summary, repeats_summary))

write.csv(summaries, "results/information_content/stats.csv")

KWTest <- kruskal.test(sample_df$Value, sample_df$Annotation)

