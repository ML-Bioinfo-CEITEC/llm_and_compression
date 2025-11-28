from llm_and_compression.utils.metrics import (
    bits_per_base,
    compression_percentage,
)
from llm_and_compression.utils.sequence_complexity import (
    seq_complexity,
    seq_entropy,
)


def get_stats(num_compressed_bits: int, dna_seq: str, compute_complexity: bool = True):
    complexity = None
    entropy = None
    if compute_complexity:
        complexity = seq_complexity(dna_seq)
        entropy = seq_entropy(dna_seq)

    comp_percentage = compression_percentage(num_compressed_bits, dna_seq)
    bpb = bits_per_base(num_compressed_bits, len(dna_seq))

    return {
        "comp_percentage": comp_percentage,
        "bpb": bpb,
        "complexity": complexity,
        "entropy": entropy,
    }
