#!/bin/bash
for chrom_path in ../../../data/hg38/*.fa.gz;
do
    filename=$(basename -- "$chrom_path")
    extension="${filename##*.}"
    filename="${filename%.*}" # remove .gz
    filename="${filename%.*}" # remove .fa
    echo $filename
    #uv run compress_fasta.py $chrom_path ../../results/human.csv --run_name $filename --method LLM --hf_model_repo vojtam/DNAGPT2_128
    
    # uv run compress_fasta.py $chrom_path ../../results/human.csv --run_name "$filename"_compress_level_9 --method gzip
    uv run compress_fasta.py $chrom_path --output_table_path ../../../results/experiments/baseline_human.csv --run_name "$filename" --method baseline
done
