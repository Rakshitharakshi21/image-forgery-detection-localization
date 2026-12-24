"""Unit tests for helper functions in scripts/audit_dataset.py."""

import sys
import unittest
from pathlib import Path

import numpy as np

# Allow importing from scripts/ when running this test directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_dataset import binarize_mask, compute_area_stats


class TestAuditHelpers(unittest.TestCase):
    """Sanity checks for mask binarization and area_ratio calculation."""

    def test_binarize_mask_threshold_127(self) -> None:
        gray = np.array(
            [
                [0, 126, 127],
                [128, 200, 255],
            ],
            dtype=np.uint8,
        )
        expected = np.array(
            [
                [0, 0, 0],
                [1, 1, 1],
            ],
            dtype=np.uint8,
        )
        result = binarize_mask(gray, threshold=127)
        np.testing.assert_array_equal(result, expected)

    def test_area_ratio_synthetic_mask(self) -> None:
        # 10x10 mask with two separate forged blobs:
        #   - 2x2 block = 4 pixels at rows 1..2, cols 1..2
        #   - 1x1 pixel = 1 pixel at row 6, col 8
        # Total forged = 5 / 100 = 0.05
        # Overall bounding box covers rows 1..6 (height 6) and cols 1..8 (width 8) -> 48 / 100 = 0.48
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[1:3, 1:3] = 1
        mask[6, 8] = 1

        stats = compute_area_stats(mask, image_width=10, image_height=10)
        self.assertEqual(stats["forged_pixels"], 5)
        self.assertAlmostEqual(stats["area_ratio"], 0.05, places=6)
        self.assertEqual(stats["num_components"], 2)
        self.assertAlmostEqual(stats["bbox_area_ratio"], 0.48, places=6)

    def test_area_ratio_empty_mask(self) -> None:
        mask = np.zeros((8, 12), dtype=np.uint8)
        stats = compute_area_stats(mask, image_width=12, image_height=8)
        self.assertEqual(stats["forged_pixels"], 0)
        self.assertEqual(stats["area_ratio"], 0.0)
        self.assertEqual(stats["num_components"], 0)
        self.assertEqual(stats["bbox_area_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
