"""Frozen balanced design for the long-cavity four-parameter dataset."""

import hashlib


DESIGN_VERSION = "dispersion-four-parameter-v1"
OUTPUT_FRACTIONS = tuple(index / 100 for index in range(5, 41, 5))
SPLIT_SEEDS = {
    "train": (23001, 23002),
    "validation": (23101, 23102),
    "test": (23201, 23202, 23203),
}
ANCHORS = (
    (15.0, 11.5, 35.0),
    (15.0, 11.5, 25.0),
    (15.0, 11.5, 95.0),
    (14.0, 11.5, 35.0),
    (16.0, 11.5, 35.0),
    (15.0, 10.5, 35.0),
    (15.0, 12.5, 35.0),
    (15.0, 11.5, 60.0),
)


def _identity(*values):
    text = "|".join((DESIGN_VERSION, *(format(value, ".12g") for value in values)))
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def build_dispersion_design():
    from torch.quasirandom import SobolEngine

    unit = SobolEngine(3, scramble=True, seed=20260923).draw(592).double().tolist()
    points = [(14.0 + 2.0 * a, 10.5 + 2.0 * b, 25.0 + 70.0 * c)
              for a, b, c in unit]
    rows = []
    for index, values in enumerate(points):
        split = "train" if index < 400 else "validation" if index < 500 else "test"
        rows.append((f"sobol-{index:04d}", split, False, values))
    rows.extend((f"anchor-{index:02d}", "test", True, values)
                for index, values in enumerate(ANCHORS))

    configurations, runs = [], []
    for point_id, split, is_anchor, (edf, smf, pump) in rows:
        for oc_class, fraction in enumerate(OUTPUT_FRACTIONS):
            configuration_id = _identity(edf, smf, pump, fraction)
            configuration = {
                "configuration_id": configuration_id,
                "continuous_point_id": point_id,
                "split": split,
                "is_anchor": is_anchor,
                "edf_length_m": edf,
                "smf_length_m": smf,
                "pump_mW": pump,
                "oc_class": oc_class,
                "output_fraction": fraction,
            }
            configurations.append(configuration)
            for seed in SPLIT_SEEDS[split]:
                runs.append({
                    "run_id": f"{configuration_id}-{seed}",
                    "configuration_id": configuration_id,
                    "continuous_point_id": point_id,
                    "split": split,
                    "seed": seed,
                })
    return {
        "metadata": {
            "design_version": DESIGN_VERSION,
            "sobol_seed": 20260923,
            "output_fractions": OUTPUT_FRACTIONS,
            "split_seeds": SPLIT_SEEDS,
        },
        "configurations": configurations,
        "runs": runs,
    }
