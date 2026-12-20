"""Sanity check verifying that set_seed produces repeatable random numbers."""

import random
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

# Allow importing from src/ when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import set_seed


class TestSetSeed(unittest.TestCase):
    """Tests that resetting the seed reproduces the exact same values."""

    def test_python_random_is_repeatable(self) -> None:
        set_seed(42)
        first = [random.random() for _ in range(5)]

        set_seed(42)
        second = [random.random() for _ in range(5)]

        self.assertEqual(first, second)

    def test_numpy_random_is_repeatable(self) -> None:
        set_seed(42)
        first = np.random.rand(5)

        set_seed(42)
        second = np.random.rand(5)

        np.testing.assert_array_equal(first, second)

    def test_torch_random_is_repeatable(self) -> None:
        set_seed(42)
        first = torch.rand(5)

        set_seed(42)
        second = torch.rand(5)

        self.assertTrue(torch.equal(first, second))

    def test_different_seeds_give_different_values(self) -> None:
        set_seed(42)
        first = torch.rand(5)

        set_seed(123)
        second = torch.rand(5)

        self.assertFalse(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
