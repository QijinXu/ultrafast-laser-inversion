import numpy as np
import unittest

from laser_inv.evaluation.dispersion import summarize_candidate_set


class CandidateMetricsTest(unittest.TestCase):
    def test_reports_coverage_validity_separation_and_selection(self):
        parameters = np.array([
            [14.01, 10.51, 25.2],
            [15.00, 11.50, 60.0],
            [15.08, 11.50, 60.0],
            [15.01, 11.50, 60.0],
        ])
        valid = np.array([False, True, True, True])
        errors = {
            "autocorrelation": np.array([.50, .03, .04, .02]),
            "osa": np.array([.40, .04, .03, .01]),
            "i0_time": np.array([.30, .02, .04, .01]),
            "i0_spectrum": np.array([.30, .02, .04, .01]),
            "width_time": np.array([.20, .01, .02, .03]),
            "width_spectrum": np.array([.20, .01, .02, .03]),
        }
        summary = summarize_candidate_set(
            parameters, np.array([0, 2, 2, 2]),
            target_parameters=np.array([14., 10.5, 25.]), target_oc_class=0,
            valid=valid, physical_score=np.array([1., .20, .25, .10]),
            ranking_score=np.array([.05, .20, .30, .10]), errors=errors,
            parameter_ranges=np.array([2., 2., 70.]), separation=0.025)

        self.assertIs(summary["supervised_configuration_coverage_5pct"], True)
        self.assertEqual(summary["physical_valid_candidate_count"], 3)
        self.assertEqual(summary["physical_valid_candidate_rate"], .75)
        self.assertIs(summary["observation_success_at_least_1"], True)
        self.assertIs(summary["observation_success_at_least_3"], False)
        self.assertEqual(summary["separated_valid_configuration_count"], 2)
        self.assertEqual(summary["best_of_n"]["index"], 3)
        self.assertEqual(summary["ranked_first"]["index"], 0)
        self.assertEqual(summary["best_of_n"]["errors"]["osa"], .01)

    def test_keeps_failures_in_denominator(self):
        summary = summarize_candidate_set(
            np.zeros((2, 3)), np.zeros(2, dtype=int),
            target_parameters=np.ones(3), target_oc_class=1,
            valid=np.zeros(2, dtype=bool), physical_score=np.array([np.inf, np.inf]),
            ranking_score=np.array([2., 1.]),
            errors={name: np.array([np.inf, np.inf]) for name in
                    ("autocorrelation", "osa", "i0_time", "i0_spectrum",
                     "width_time", "width_spectrum")},
            parameter_ranges=np.ones(3))

        self.assertEqual(summary["physical_valid_candidate_rate"], 0.)
        self.assertIs(summary["observation_success_at_least_1"], False)
        self.assertEqual(summary["separated_valid_configuration_count"], 0)
        self.assertIsNone(summary["best_of_n"])
        self.assertEqual(summary["ranked_first"]["index"], 1)


if __name__ == "__main__":
    unittest.main()
