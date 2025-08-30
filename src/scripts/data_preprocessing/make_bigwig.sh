#!/bin/sh
set -eu

SIZES="../../../results/information_content/hg38.chrom.sizes"
for chrom_bed in ../../../results/information_content/fixed_N/"$1"/*.bedgraph; 
do
    [ -e "$chrom_bed" ] || { echo "No .bedgraph files found for bin $1"; exit 1; }
    DIR=$(dirname $chrom_bed)
    FILENAME=$(basename "$chrom_bed")
    CHR="${FILENAME%.bedgraph}"
    ./bedGraphToBigWig $chrom_bed $SIZES $DIR/$CHR.bw
done
