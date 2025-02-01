import numpy as np


def compression_percentage(
    compressed_bits: list[int], uncompresed: str | list[int], uncompressed_vocab_size=4
) -> float:
    """Computes compression percentage (how much space we saved by compression)

    Parameters
    ----------
    compressed_bits : int
        number of bits of the compressed representation
    uncompresed : str | List[int]
        an uncompressed sequence. Can either be raw DNA string of A, C, G, T (2bits) or
        list of token ids
    uncompressed_vocab_size : int, optional
        the number of distinct values in uncompressed sequence

    Returns
    -------
    float
        percentage indicating how much compression we achieved
    """
    percentage = (
        1 - (compressed_bits) / (len(uncompresed) * np.log2(uncompressed_vocab_size))
    ) * 100
    return percentage


def bits_per_base(compressed_size_bits: int, number_of_bases: int) -> float:
    return compressed_size_bits / number_of_bases
