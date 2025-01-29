import numpy as np


def compression_percentage(
    compressed: list[int], uncompresed: str | list[int], uncompressed_vocab_size=4
) -> float:
    """Computes compression percentage (how much space we saved by compression)

    Parameters
    ----------
    compressed : List[int]
        a sequence of 0 and 1 (1bit)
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
        1
        - (len(compressed) * np.log2(2))
        / (len(uncompresed) * np.log2(uncompressed_vocab_size))
    ) * 100
    return percentage


def bits_per_base(compressed_size_bits: int, number_of_bases: int) -> float:
    return compressed_size_bits / number_of_bases
