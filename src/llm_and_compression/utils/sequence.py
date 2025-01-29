from functools import reduce

import numpy as np


def save_array(arr: np.array, filename: str) -> None:
    """
    Save a large numpy array to disk using memory mapping.

    Parameters:
    arr: numpy.ndarray - The array to save
    filename: str - The filename to save to
    """
    # Save array with memory mapping
    fp = np.memmap(filename, dtype=arr.dtype, mode="w+", shape=arr.shape)
    fp[:] = arr[:]
    # Flush to disk
    fp.flush()
    del fp


def np_search_sequence(a, seq: str, distance: int = 1) -> int:
    return np.where(
        reduce(
            lambda a, b: a & b,
            (
                (
                    np.concatenate(
                        [
                            (a == s)[i * distance :],
                            np.zeros(i * distance, dtype=np.uint8),
                        ],
                        dtype=np.uint8,
                    )
                )
                for i, s in enumerate(seq)
            ),
        )
    )[0]
