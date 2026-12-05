import unittest

import numpy as np

from samot.contour_rule import signed


class ContourDistanceTest(unittest.TestCase):
    def test_frame_edge_does_not_create_a_contour(self):
        mask = np.zeros((21, 21), dtype=bool)
        mask[10:17, 5:10] = True
        self.assertEqual(signed(mask)[20, 7], -4)
        self.assertEqual(signed(~mask)[20, 7], 4)

    def test_uniform_masks_saturate_without_a_boundary(self):
        for height, width in [(1, 1), (1, 20), (20, 1), (20, 30)]:
            mask = np.zeros((height, width), dtype=bool)
            np.testing.assert_array_equal(signed(mask), -8)
            np.testing.assert_array_equal(signed(~mask), 8)

    def test_nearest_in_image_pixel_for_all_three_by_three_masks(self):
        positions = np.indices((3, 3)).reshape(2, -1).T
        for bits in range(1, 511):
            values = ((bits >> np.arange(9)) & 1).astype(bool)
            expected = []
            for point, value in zip(positions, values):
                neighbors = positions[values != value]
                distance = np.abs(neighbors - point).max(axis=1).min()
                expected.append(distance if value else -distance)
            np.testing.assert_array_equal(signed(values.reshape(3, 3)).ravel(), expected)


if __name__ == "__main__":
    unittest.main()
