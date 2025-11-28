from abc import ABC, abstractmethod
from typing import List, Union

import numpy as np


class ProbabilityModel(ABC):
    """Abstract base class for probability models used in arithmetic coding."""

    @abstractmethod
    def get_total(self, position: int = 0) -> int:
        """Get the total frequency/count for the cumulative distribution."""
        pass

    @abstractmethod
    def get_low(self, symbol: Union[int, str], position: int = 0) -> int:
        """Get the low bound of the symbol's frequency range."""
        pass

    @abstractmethod
    def get_high(self, symbol: Union[int, str], position: int = 0) -> int:
        """Get the high bound of the symbol's frequency range."""
        pass

    @abstractmethod
    def find_correct_interval(self, target: int, position: int = 0) -> Union[int, str]:
        """Find the symbol corresponding to the target frequency using binary search."""
        pass

    @abstractmethod
    def update_table(self, symbol: Union[int, str]) -> None:
        """Update the frequency table with the given symbol."""
        pass

    @abstractmethod
    def _scale_fix_cdf(self, cdf: np.ndarray, scale_factor: int) -> np.ndarray:
        """Makes sure that the cumulative distribution is strictly increasing"""
        pass

    @abstractmethod
    def reset_state(self) -> None:
        """Reset the model state."""
        pass

    @property
    @abstractmethod
    def input_ids(self) -> List[Union[int, str]]:
        """The input data (tokens) to be encoded."""
        pass
