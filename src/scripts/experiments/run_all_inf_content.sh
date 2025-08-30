#!/bin/bash
for chrom_path in ../../../data/remaining/*.fa.gz;
do
    filename=$(basename -- "$chrom_path")
    extension="${filename##*.}"
    filename="${filename%.*}" # remove .gz
    filename="${filename%.*}" # remove .fa
    echo $filename
    uv run compress_fasta.py $chrom_path --run_name $filename --method GPT --hf_model_repo vojtam/DNAGPT2_128 --information_content_path ../../../results/information_content/fixed_N/$filename.bedgraph
done
