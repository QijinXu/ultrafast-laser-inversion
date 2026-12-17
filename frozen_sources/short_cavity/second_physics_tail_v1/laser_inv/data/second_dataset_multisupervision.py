"""A/B/C/D supervision over frozen compatible CNT labels."""

import math

import torch
from torch.utils.data import Dataset

from laser_inv.data.raw_store import _file_sha256
from laser_inv.data.second_dataset_compatibility import (
    validate_direct_compatible_labels,
)
from laser_inv.data.second_dataset_inverse import SecondDatasetInverseDataset


class CompatibleSecondDataset(Dataset):
    def __init__(self, base, artifact, *, seed=0, strategy="B"):
        if type(base) is not SecondDatasetInverseDataset:
            raise ValueError("compatible supervision requires exact base dataset type")
        if strategy not in tuple("ABCD"):
            raise ValueError("compatible strategy must be A, B, C or D")
        validate_direct_compatible_labels(artifact, base.root)
        if any(record.get("split") != "train" for record, _ in base.rows):
            raise ValueError("compatible supervision requires a train dataset")

        self.base = base
        self.strategy = strategy
        self._generator = torch.Generator()
        self._target_indices = {}
        for index, (record, payload) in enumerate(base.rows):
            case_id = record.get("case_id")
            expected = artifact["records"].get(case_id)
            actual_parameters = [record.get(key) for key in ("edf_m", "smf_m", "pump_mW")]
            record_path = base.root / "cases" / str(case_id) / "record.json"
            if (expected is None or case_id in self._target_indices
                    or record.get("configuration_id") != expected["configuration_id"]
                    or actual_parameters != expected["parameters"]
                    or record.get("output_fraction") != expected["output_fraction"]
                    or record.get("seed") != expected["seed"]
                    or record.get("curves_sha256") != expected["payload_sha256"]
                    or _file_sha256(record_path) != expected["record_sha256"]
                    or _file_sha256(payload) != expected["payload_sha256"]
                    or base[index]["oc_class"] != expected["oc_class"]):
                raise ValueError("base record identity does not match compatible artifact")
            self._target_indices[case_id] = index
        if set(self._target_indices) != set(artifact["records"]):
            raise ValueError("compatible supervision requires the complete train dataset")

        self._labels = artifact["labels_by_observation"]
        self._modes = {}
        for observation, labels in self._labels.items():
            grouped = {}
            for label in labels:
                grouped.setdefault(artifact["mode_ids"][observation][label], []).append(label)
            self._modes[observation] = tuple(
                tuple(sorted(grouped[mode])) for mode in sorted(grouped))
        self._pairs = tuple(
            (self._target_indices[observation], target)
            for observation in self._target_indices
            for target in self._labels[observation])
        self._edge_error = {
            (edge["observation_case_id"], edge["label_case_id"]):
            max(edge["errors"].values()) for edge in artifact["edges"]
        }
        self.set_supervision_seed(seed)

    def __len__(self):
        return len(self._pairs) if self.strategy == "A" else len(self.base)

    def _one_target(self, observation, target_id):
        target = self.base[self._target_indices[target_id]]
        result = dict(observation)
        result.update({
            "parameters": target["parameters"],
            "oc_class": target["oc_class"],
            "observation_case_id": observation["case_id"],
            "target_case_id": target_id,
        })
        return result

    def __getitem__(self, index):
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("compatible supervision requires single-process loading")
        if self.strategy == "A":
            observation_index, target_id = self._pairs[index]
            return self._one_target(self.base[observation_index], target_id)
        observation = self.base[index]
        observation_id = observation["case_id"]
        labels = self._labels[observation_id]
        if self.strategy == "B":
            modes = self._modes[observation_id]
            mode = modes[int(torch.randint(len(modes), (1,), generator=self._generator))]
            target = mode[int(torch.randint(len(mode), (1,), generator=self._generator))]
            return self._one_target(observation, target)

        targets = [self.base[self._target_indices[target]] for target in labels]
        if self.strategy == "C":
            weights = torch.ones(len(labels), dtype=torch.float32)
        else:
            weights = torch.tensor([
                1.0 if target == observation_id else math.exp(
                    -self._edge_error[(observation_id, target)] / .05)
                for target in labels], dtype=torch.float32)
        weights /= weights.sum()
        selected = int(torch.multinomial(weights, 1, generator=self._generator))
        result = self._one_target(observation, labels[selected])
        result.update({
            "compatible_target_case_ids": labels,
            "compatible_parameters": torch.stack(
                [target["parameters"] for target in targets]),
            "compatible_oc_class": torch.tensor(
                [target["oc_class"] for target in targets], dtype=torch.long),
            "compatible_weights": weights,
        })
        return result

    def set_supervision_seed(self, seed):
        self._generator.manual_seed(seed)

    def get_supervision_rng_state(self):
        return self._generator.get_state().clone()

    def set_supervision_rng_state(self, state):
        self._generator.set_state(state.detach().cpu().clone())
