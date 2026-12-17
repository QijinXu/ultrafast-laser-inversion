"""One-target sampling from direct-compatible dispersion labels."""

import json
import math
import numbers

import torch
from torch.utils.data import Dataset

from .dispersion_compatibility import validate_direct_compatible_labels
from .dispersion_inverse import DispersionInverseDataset


class CompatibleDispersionDataset(Dataset):
    def __init__(self, base, artifact, *, seed=0, strategy="B"):
        if type(base) is not DispersionInverseDataset:
            raise ValueError("compatible supervision requires exact base dataset type")
        if base.split != "train":
            raise ValueError("compatible supervision requires a train dataset")
        if not base.include_physics:
            raise ValueError("compatible supervision requires physics states")
        validate_direct_compatible_labels(artifact, base.root)
        if strategy not in tuple("ABCD"):
            raise ValueError("compatible strategy must be A, B, C or D")

        self.base = base
        self.strategy = strategy
        self._generator = torch.Generator()
        self._target_indices = {}
        for index, (configuration, payload, run_id, record) in enumerate(base.rows):
            expected = artifact["records"].get(run_id)
            record_path = base.root / "records" / f"{run_id}.json"
            oc_class = configuration.get("oc_class")
            valid_oc = (isinstance(oc_class, numbers.Real)
                        and not isinstance(oc_class, bool)
                        and math.isfinite(float(oc_class))
                        and float(oc_class).is_integer()
                        and 0 <= int(oc_class) <= 7)
            if (expected is None or run_id in self._target_indices
                    or configuration.get("configuration_id") != expected["configuration_id"]
                    or torch.tensor([configuration[key] for key in
                                     ("edf_length_m", "smf_length_m", "pump_mW")],
                                    dtype=torch.float32).tolist()
                    != expected["parameters"]
                    or not valid_oc or int(oc_class) != int(expected["oc_class"])
                    or record != json.loads(record_path.read_text(encoding="utf-8"))
                    or record.get("file_sha256") != expected["payload_sha256"]
                    or payload.resolve()
                    != (base.root / record.get("relative_npz", "")).resolve()):
                raise ValueError("base record identity does not match compatible artifact")
            self._target_indices[run_id] = index
        if set(self._target_indices) != set(artifact["records"]):
            raise ValueError("base record identity does not match compatible artifact")
        self._labels = artifact["labels_by_observation"]
        self._modes = {}
        for observation_id, labels in artifact["labels_by_observation"].items():
            grouped = {}
            for label in labels:
                grouped.setdefault(artifact["mode_ids"][observation_id][label], []).append(label)
            self._modes[observation_id] = tuple(
                tuple(sorted(grouped[mode])) for mode in sorted(grouped))
        self._pairs = tuple(
            (self._target_indices[observation_id], label_id)
            for observation_id in self._target_indices
            for label_id in self._labels[observation_id])
        self._edge_error = {
            (edge["observation_run_id"], edge["label_run_id"]):
            max(edge["errors"].values())
            for edge in artifact["edges"]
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
            "warm_start": {
                "final_field": target["physics"]["final_field"],
                "final_rng_state": target["physics"]["final_rng_state"],
            },
            "observation_run_id": observation["run_id"],
            "target_run_id": target_id,
            "physics_source_run_id": target_id,
        })
        return result

    def __getitem__(self, index):
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("compatible supervision requires single-process loading")
        if self.strategy == "A":
            observation_index, target_id = self._pairs[index]
            return self._one_target(self.base[observation_index], target_id)
        observation = self.base[index]
        labels = self._labels[observation["run_id"]]
        if self.strategy in "CD":
            targets = [self.base[self._target_indices[target_id]]
                       for target_id in labels]
            if self.strategy == "C":
                weights = torch.ones(len(labels), dtype=torch.float32)
            else:
                weights = torch.tensor([
                    1.0 if target_id == observation["run_id"] else math.exp(
                        -self._edge_error[(observation["run_id"], target_id)] / .05)
                    for target_id in labels], dtype=torch.float32)
            weights /= weights.sum()
            selected = int(torch.multinomial(
                weights, 1, generator=self._generator))
            result = self._one_target(observation, labels[selected])
            result.update({
                "compatible_target_run_ids": labels,
                "compatible_parameters": torch.stack(
                    [target["parameters"] for target in targets]),
                "compatible_oc_class": torch.tensor(
                    [target["oc_class"] for target in targets], dtype=torch.long),
                "compatible_weights": weights,
                "physics_target_index": selected,
            })
            return result
        modes = self._modes[observation["run_id"]]
        mode = modes[int(torch.randint(len(modes), (1,), generator=self._generator))]
        target_id = mode[int(torch.randint(len(mode), (1,), generator=self._generator))]
        return self._one_target(observation, target_id)

    def set_supervision_seed(self, seed):
        self._generator.manual_seed(seed)

    def get_supervision_rng_state(self):
        return self._generator.get_state().clone()

    def set_supervision_rng_state(self, state):
        self._generator.set_state(state.detach().cpu().clone())
