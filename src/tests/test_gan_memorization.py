"""Tests for the StyleGAN2-ADA memorization check (CPU only; no feature model)."""

import unittest

import numpy as np

from src.component import gan_memorization as gm


def _images(values: list[int]) -> np.ndarray:
    """Constant 2x2x3 images, one per value."""
    return np.stack([np.full((2, 2, 3), v, np.uint8) for v in values])


class NearestTest(unittest.TestCase):
    def test_copy_has_distance_zero_and_points_to_its_source(self) -> None:
        train_f = np.array([[0.0, 0.0], [5.0, 5.0], [1.0, 0.0]])
        train_px, train_lab = _images([10, 200, 60]), np.array([0, 1, 0])
        feat_d, pix_d, arg = gm.nearest_same_class(
            train_f[[2, 1]], train_px[[2, 1]], np.array([0, 1]), train_f, train_px, train_lab, n_classes=2)
        self.assertEqual(feat_d.tolist(), [0.0, 0.0])
        self.assertEqual(pix_d.tolist(), [0.0, 0.0])
        self.assertEqual(arg.tolist(), [2, 1])

    def test_nearest_is_within_the_same_class(self) -> None:
        train_f = np.array([[0.0, 0.0], [0.1, 0.0], [3.0, 0.0]])
        train_px, train_lab = _images([0, 0, 255]), np.array([0, 1, 1])
        # the first query is identical to training image 0, but that image is class 0
        query_f = np.array([[0.0, 0.0], [0.0, 0.0]])
        feat_d, pix_d, arg = gm.nearest_same_class(
            query_f, _images([0, 0]), np.array([1, 0]), train_f, train_px, train_lab, n_classes=2)
        self.assertEqual(arg.tolist(), [1, 0])
        self.assertAlmostEqual(feat_d[0], 0.1)
        self.assertEqual(pix_d[0], 0.0)

    def test_pixel_distance_is_on_the_0_1_scale(self) -> None:
        _, pix_d, _ = gm.nearest_same_class(
            np.zeros((1, 2)), _images([255]), np.array([0]), np.zeros((1, 2)), _images([0]), np.array([0]),
            n_classes=1)
        self.assertAlmostEqual(pix_d[0], np.sqrt(2 * 2 * 3))  # 12 values, each 1.0 apart


class SummaryTest(unittest.TestCase):
    def test_copies_fall_below_the_held_out_percentiles(self) -> None:
        held = np.linspace(1.0, 2.0, 101)
        out = gm.summarize(np.zeros(10), np.zeros(10), held, held, np.zeros(10, int), n_classes=1)
        for space in ("inception", "pixel"):
            self.assertEqual(out[space]["gen_share_below_real_p1"], 1.0)
            self.assertEqual(out[space]["gen_share_below_real_p5"], 1.0)
        self.assertEqual(out["worst_classes_share_below_p1"][0], 1.0)

    def test_images_like_the_held_out_ones_are_near_the_expected_shares(self) -> None:
        rng = np.random.default_rng(0)
        held, gen = rng.normal(size=20000), rng.normal(size=20000)
        out = gm.summarize(gen, gen, held, held, np.zeros(20000, int), n_classes=1)
        self.assertAlmostEqual(out["inception"]["gen_share_below_real_p1"], 0.01, delta=0.003)
        self.assertAlmostEqual(out["inception"]["gen_share_below_real_p5"], 0.05, delta=0.006)

    def test_worst_classes_are_ranked_and_keyed_by_class(self) -> None:
        held = np.linspace(1.0, 2.0, 101)
        gen = np.array([0.0, 0.0, 5.0, 0.0, 5.0, 5.0])
        labels = np.array([0, 0, 0, 1, 1, 1])
        worst = gm.summarize(gen, gen, held, held, labels, n_classes=2)["worst_classes_share_below_p1"]
        self.assertEqual(list(worst), [0, 1])
        self.assertAlmostEqual(worst[0], 2 / 3)
        self.assertAlmostEqual(worst[1], 1 / 3)


class GridTest(unittest.TestCase):
    def test_closest_pairs_side_by_side(self) -> None:
        gen_px, train_px = _images([1, 2, 3]), _images([7, 8])
        grid = gm.closest_grid(gen_px, train_px, np.array([0.5, 0.1, 0.9]), np.array([0, 1, 0]), k=2)
        self.assertEqual(grid.shape, (4, 5, 3))  # 2 rows of 2 px; 2 + 1 separator + 2 columns
        self.assertEqual(grid[0, 0, 0], 2)  # closest generated image first
        self.assertEqual(grid[0, 2, 0], 255)  # white separator
        self.assertEqual(grid[0, 3, 0], 8)  # its nearest training image


if __name__ == "__main__":
    unittest.main()
