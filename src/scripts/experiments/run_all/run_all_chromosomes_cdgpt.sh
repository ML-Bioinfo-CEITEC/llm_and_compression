#!/bin/bash
for chrom_path in ../../../data/chm13/chr*.fasta;
do
    filename=$(basename -- "$chrom_path")
    extension="${filename##*.}"
    filename="${filename%.*}" # remove .gz
    filename="${filename%.*}" # remove .fa
    echo $filename
    #uv run compress_fasta.py $chrom_path ../../results/human.csv --run_name $filename --method LLM --hf_model_repo vojtam/DNAGPT2_128
    
    # uv run compress_fasta.py $chrom_path ../../results/human.csv --run_name "$filename"_compress_level_9 --method gzip
    #uv run compress_fasta.py $chrom_path --output_table_path ../../../results/experiments/baseline_human.csv --run_name "$filename" --method baseline
    # uv run compress_fasta.py $chrom_path --method megaDNA --run_name "$filename" --output_table_path ../../../results/experiments/megaDNA_human.csv 
    # uv run --no-sync compress_fasta.py $chrom_path --method hyena --run_name "$filename" --output_table_path ../../../results/experiments/hyena_chrM13_T2T_131k_context_65k_stride.csv 
                                                                                                                                   
    uv run --no-sync compress_fasta.py $chrom_path --method cdgpt --run_name "$filename" --output_table_path ../../../results/experiments/cdgpt_chrM13_T2T_1k_context_256_stride.csv 
    #uv run --no-sync compress_fasta.py $chrom_path --method GPT --run_name "$filename" --output_table_path ../../../results/experiments/DNAGPT_chrM13_T2T.csv --hf_model_repo vojtam/DNAGPT2_128
    # uv run --no-sync compress_fasta.py $chrom_path --method megaDNA --run_name "$filename" --output_table_path ../../../results/experiments/megaDNA_chrM13_T2T.csv 
done
