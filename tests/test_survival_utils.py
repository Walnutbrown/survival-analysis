import unittest

import numpy as np

from src.models.survival_utils import aft_survival_probability, make_aft_bounds


class AFTLabelTests(unittest.TestCase):
    def test_right_censoring_is_lower_bounded(self):
        lower, upper = make_aft_bounds([10, 20], [1, 0])
        np.testing.assert_array_equal(lower, [10, 20])
        np.testing.assert_array_equal(upper[:1], [10])
        self.assertTrue(np.isinf(upper[1]) and upper[1] > 0)

    def test_survival_is_monotone_and_bounded(self):
        values = aft_survival_probability([10], [1, 10, 100], distribution="extreme")
        self.assertEqual(values.shape, (1, 3))
        self.assertTrue(np.all((values >= 0) & (values <= 1)))
        self.assertGreaterEqual(values[0, 0], values[0, 1])
        self.assertGreaterEqual(values[0, 1], values[0, 2])


if __name__ == "__main__":
    unittest.main()
