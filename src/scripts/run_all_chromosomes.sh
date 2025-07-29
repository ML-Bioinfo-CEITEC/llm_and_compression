#!/bin/bash
for chrom_path in ../../data/hg38_remaining/*.fa.gz;
do
    filename=$(basename -- "$chrom_path")
    extension="${filename##*.}"
    filename="${filename%.*}" # remove .gz
    filename="${filename%.*}" # remove .fa
    echo $filename
    #uv run compress_fasta.py $chrom_path ../../results/human.csv --run_name $filename --method LLM --hf_model_repo vojtam/DNAGPT2_128
    
    uv run compress_fasta.py $chrom_path ../../results/human.csv --run_name "$filename"_compress_level_9 --method gzip
done
