import subprocess

sizes = [2**exponent for exponent in range(4, 14, 1)]  # 16 up to 8192
seq_path = "/home/jovyan/diplomka/llm_and_compression/data/Myxococcus/GCF_006636215.1_ASM663621v1_genomic.fna"
script_path = "/home/jovyan/diplomka/llm_and_compression/src/scripts/experiments/compress_fasta.py"
results_table_path = "/home/jovyan/diplomka/llm_and_compression/results/experiments/myxococcus_megaDNA.csv"
for size in sizes:
    hf_repo = f"vojtam/DNAGPT2_{size}"
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            script_path,
            seq_path,
            "--method",
            "megaDNA",
            "--run_name",
            "myxococcus",
            "--output_table_path",
            results_table_path,
            "--hf_model_repo",
            hf_repo,
        ]
    )
