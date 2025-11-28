#!/bin/bash
for chrom_path in ../../../data/hg38/chr*.fa.gz;
do
    filename=$(basename -- "$chrom_path")
    extension="${filename##*.}"
    filename="${filename%.*}" # remove .gz
    filename="${filename%.*}" # remove .fa
    echo $filename
    uv run --no-sync compress_fasta.py $chrom_path --run_name $filename --method GPT --hf_model_repo vojtam/DNAGPT2_32 --information_content_path ../../../results/information_content/hg38/32/per_token/$filename.bedgraph
done
