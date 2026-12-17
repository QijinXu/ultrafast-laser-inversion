from collections import Counter, defaultdict
import unittest

from laser_inv.data.dispersion_design import build_dispersion_design


class DispersionDesignTests(unittest.TestCase):
    def test_frozen_design_counts_balance_and_leakage(self):
        design = build_dispersion_design()
        configurations = design["configurations"]
        runs = design["runs"]

        self.assertEqual(len(configurations), 4800)
        self.assertEqual(len(runs), 10400)
        self.assertEqual(Counter(row["split"] for row in configurations), {
            "train": 3200, "validation": 800, "test": 800})
        self.assertEqual(set(Counter(row["oc_class"] for row in configurations).values()), {600})
        self.assertTrue(all(row["split"] == "test" for row in configurations if row["is_anchor"]))
        self.assertEqual(len({row["configuration_id"] for row in configurations}), 4800)
        self.assertEqual(len({row["run_id"] for row in runs}), 10400)

        point_splits = defaultdict(set)
        for row in configurations:
            point_splits[row["continuous_point_id"]].add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in point_splits.values()))

    def test_design_is_reproducible(self):
        self.assertEqual(build_dispersion_design(), build_dispersion_design())


if __name__ == "__main__":
    unittest.main()
