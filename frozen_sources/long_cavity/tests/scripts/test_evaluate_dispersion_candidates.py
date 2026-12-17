import json
from pathlib import Path
import tempfile
import unittest

from scripts.evaluate_dispersion_candidates import (
    aggregate_seed_evaluations, manifest_dataset_split, manifest_sha256,
    resolve_observations,
    summarize_checkpoint_directory,
)


class DispersionCandidateEvaluationTest(unittest.TestCase):
    def test_manifest_protocol_selects_the_dataset_split(self):
        self.assertEqual(manifest_dataset_split(
            {"protocol": "dispersion-freeze-v1"}), "validation")
        self.assertEqual(manifest_dataset_split(
            {"protocol": "dispersion-test-v1"}), "test")
        with self.assertRaisesRegex(ValueError, "protocol"):
            manifest_dataset_split({"protocol": "other"})

    def test_resolves_manifest_run_ids_in_frozen_order(self):
        dataset = [{"run_id": "b"}, {"run_id": "a"}, {"run_id": "c"}]
        manifest = {"run_ids": ["c", "a"]}
        indices = resolve_observations(dataset, manifest=manifest, indices=None)
        self.assertEqual([dataset[index]["run_id"] for index in indices], ["c", "a"])
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            resolve_observations(dataset, manifest=manifest, indices=[0])

    def test_limits_frozen_observations_in_manifest_order(self):
        dataset = [{"run_id": value} for value in ("d", "b", "a", "c")]
        manifest = {"run_ids": ["a", "b", "c", "d"]}
        indices = resolve_observations(
            dataset, manifest=manifest, indices=None, max_observations=2)
        self.assertEqual([dataset[index]["run_id"] for index in indices], ["a", "b"])
        with self.assertRaisesRegex(ValueError, "max_observations"):
            resolve_observations(
                dataset, manifest=manifest, indices=None, max_observations=0)

    def test_selects_disjoint_manifest_positions(self):
        dataset = [{"run_id": value} for value in ("d", "b", "a", "c")]
        manifest = {"run_ids": ["a", "b", "c", "d"]}
        indices = resolve_observations(
            dataset, manifest=manifest, indices=None,
            manifest_positions=[1, 3])
        self.assertEqual([dataset[index]["run_id"] for index in indices],
                         ["b", "d"])
        with self.assertRaisesRegex(ValueError, "manifest_positions"):
            resolve_observations(
                dataset, manifest=manifest, indices=None,
                manifest_positions=[1, 1])
        with self.assertRaisesRegex(ValueError, "manifest_positions"):
            resolve_observations(
                dataset, manifest=manifest, indices=None,
                manifest_positions=[4])
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            resolve_observations(
                dataset, manifest=manifest, indices=None,
                manifest_positions=[1], max_observations=2)

    def test_rejects_missing_or_duplicate_manifest_run_ids(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            resolve_observations([{"run_id": "a"}],
                                 manifest={"run_ids": ["b"]}, indices=None)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            resolve_observations([{"run_id": "a"}, {"run_id": "a"}],
                                 manifest={"run_ids": ["a"]}, indices=None)

    def test_requires_seed_majority_and_keeps_first_seed_ranking_score(self):
        rows = [
            {"passed": True, "score": .20, "errors": {"autocorrelation": .01}},
            {"passed": False, "score": .90, "errors": {"autocorrelation": .50}},
            {"passed": True, "score": .10, "errors": {"autocorrelation": .03}},
        ]
        result = aggregate_seed_evaluations(rows)
        self.assertTrue(result["valid"])
        self.assertEqual(result["successful_seeds"], 2)
        self.assertAlmostEqual(result["ranking_score"], .20)
        self.assertAlmostEqual(result["physical_score"], .20)
        self.assertAlmostEqual(result["errors"]["autocorrelation"], .03)

    def test_execution_failure_is_not_a_physical_negative(self):
        with self.assertRaises(RuntimeError):
            aggregate_seed_evaluations([
                {"execution_failed": True, "error": "OOM"},
                {"passed": False, "score": 1., "errors": {"autocorrelation": 1.}},
                {"passed": False, "score": 1., "errors": {"autocorrelation": 1.}},
            ])

    def test_aggregates_only_a_complete_identity_bound_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = {
                "run_ids": [f"run-{index}" for index in range(32)],
                "payload_sha256": [f"{index:064x}" for index in range(32)],
                "num_samples": 50,
                "seeds": [1, 2, 3],
            }
            digest = manifest_sha256(manifest)
            seed_rows = [{
                "seed": seed, "score": .2,
                "errors": {name: .01 for name in (
                    "autocorrelation", "osa", "i0_time", "i0_spectrum",
                    "width_time", "width_spectrum")},
                "passed": True, "stable_single_pulse": 1,
                "round_trips": 4000,
            } for seed in manifest["seeds"]]
            for index, (run_id, payload_hash) in enumerate(zip(
                    manifest["run_ids"], manifest["payload_sha256"])):
                candidates = [{"physical_score": .2 + index / 1000,
                               "ranking_score": .3,
                               "valid": candidate < index % 5,
                               "errors": {"osa": .01}, "seeds": seed_rows}
                              for candidate in range(50)]
                summary = {
                    "candidate_count": 50,
                    "supervised_configuration_coverage_5pct": index < 16,
                    "observation_success_at_least_1": index % 4 != 0,
                    "observation_success_at_least_3": index % 4 == 1,
                    "separated_valid_configuration_count": index % 6,
                    "physical_valid_candidate_count": index % 5,
                    "physical_valid_candidate_rate": (index % 5) / 50,
                    "ranked_first": {"valid": index % 2 == 0,
                                     "physical_score": .3, "errors": {"osa": .01}},
                    "best_of_n": None,
                }
                (root / f"observation_{index:04d}_{run_id}.json").write_text(
                    json.dumps({
                        "run_id": run_id, "payload_sha256": payload_hash,
                        "manifest_sha256": digest,
                        "checkpoint_sha256": "f" * 64,
                        "checkpoint_step": 120000, "model_type": "edm",
                        "observation_index": index, "seeds": [1, 2, 3],
                        "summary": summary, "parameters": [[0, 0, 0]] * 50,
                        "oc_class": [0] * 50, "candidates": candidates,
                    }), encoding="utf-8")
            result = summarize_checkpoint_directory(root, manifest)
            self.assertEqual(result["observations"], 32)
            self.assertEqual(result["candidate_attempts"], 1600)
            self.assertEqual(result["coverage_5pct"], .5)
            self.assertEqual(result["coverage_5pct_count"], 16)
            self.assertEqual(result["success_1"], .75)
            self.assertEqual(result["success_1_count"], 24)
            self.assertEqual(result["success_3"], .25)
            self.assertEqual(result["success_3_count"], 8)
            self.assertEqual(result["separated_valid_total"], sum(i % 6 for i in range(32)))
            self.assertEqual(result["valid_candidates"], sum(i % 5 for i in range(32)))
            self.assertEqual(result["ranked_valid_rate"], .5)
            self.assertEqual(result["ranked_valid_count"], 16)
            self.assertEqual(result["step"], 120000)
            self.assertEqual(result["checkpoint_sha256"], "f" * 64)

            first_path = root / "observation_0000_run-0.json"
            complete = json.loads(first_path.read_text(encoding="utf-8"))
            incomplete = json.loads(json.dumps(complete))
            incomplete["candidates"][0]["seeds"].pop()
            first_path.write_text(json.dumps(incomplete), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seed"):
                summarize_checkpoint_directory(root, manifest)

            duplicate = json.loads(json.dumps(complete))
            duplicate["candidates"][0]["seeds"][2]["seed"] = 2
            first_path.write_text(json.dumps(duplicate), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seed"):
                summarize_checkpoint_directory(root, manifest)

            incomplete = json.loads(json.dumps(complete))
            del incomplete["candidates"][0]["seeds"][0]["round_trips"]
            first_path.write_text(json.dumps(incomplete), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seed"):
                summarize_checkpoint_directory(root, manifest)

            failed = json.loads(json.dumps(complete))
            failed["candidates"][0]["seeds"][0]["execution_failed"] = True
            first_path.write_text(json.dumps(failed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "failed"):
                summarize_checkpoint_directory(root, manifest)

            first_path.unlink()
            with self.assertRaisesRegex(ValueError, "complete"):
                summarize_checkpoint_directory(root, manifest)

    def test_aggregation_rejects_identity_mismatch_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = {"run_ids": ["run"], "payload_sha256": ["a" * 64],
                        "num_samples": 1}
            base = {
                "run_id": "run", "payload_sha256": "a" * 64,
                "manifest_sha256": manifest_sha256(manifest),
                "checkpoint_sha256": "b" * 64, "checkpoint_step": 1,
                "model_type": "edm", "summary": {
                    "candidate_count": 1,
                    "supervised_configuration_coverage_5pct": True,
                    "observation_success_at_least_1": False,
                    "observation_success_at_least_3": False,
                    "separated_valid_configuration_count": 0,
                    "physical_valid_candidate_count": 0,
                    "physical_valid_candidate_rate": 0.,
                    "ranked_first": {"valid": False, "physical_score": 1.},
                    "best_of_n": None,
                },
                "parameters": [[0., 0., 0.]], "oc_class": [0],
                "candidates": [{"valid": False, "physical_score": 1.,
                                "ranking_score": 1., "errors": {"osa": .1},
                                "seeds": []}],
            }
            path = root / "observation_0000_run.json"
            path.write_text(json.dumps({**base, "payload_sha256": "c" * 64}),
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identity"):
                summarize_checkpoint_directory(root, manifest)
            path.write_text(json.dumps({**base, "candidates": [
                {**base["candidates"][0], "physical_score": float("nan")}
            ]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-finite"):
                summarize_checkpoint_directory(root, manifest)

    def test_aggregation_requires_all_manifest_observations(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = {"run_ids": [], "payload_sha256": [], "num_samples": 50}
            with self.assertRaisesRegex(ValueError, "manifest"):
                summarize_checkpoint_directory(Path(temporary), manifest)


if __name__ == "__main__":
    unittest.main()
