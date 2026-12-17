import unittest

from scripts.benchmark_dispersion_oc_batch import validate_batch_sizes


class DispersionOcBatchBenchmarkTests(unittest.TestCase):
    def test_batch_sizes_are_ordered_divisors_of_eight(self):
        self.assertEqual(validate_batch_sizes((1, 4, 8)), (1, 4, 8))
        for invalid in ((), (1, 3), (4, 1), (1, 4, 4), (1, 4, 16)):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    validate_batch_sizes(invalid)


if __name__ == "__main__":
    unittest.main()
