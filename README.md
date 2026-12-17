# Multi-instance physics-informed diffusion for ultrafast laser design

Given an intensity autocorrelation and an optical spectrum, the model samples the output-coupling ratio, two fibre lengths and pump power. Separate models represent the long dissipative-soliton cavity and the short conventional-soliton cavity.

## Setup

Clone this repository as `code/` and extract the matching archive `Training and test data for ultrafast laser parameter inversion.zip` next to it. The two directories `code/` and `data/` should have the same parent. Run these commands in Bash with Python 3.12. Training and full held-out evaluation use a CUDA-enabled build of PyTorch 2.4.1.

```bash
cd code
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
D="$(cd ../data && pwd)"
W="$PWD/runs"
X="$W/extracted"
mkdir -p "$W"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python analysis/check_data.py "$D" --unpack "$X"
```

For an existing extraction, replace `--unpack` with `--existing`.

## Train

[TRAINING.md](TRAINING.md) lists the commands for each cavity. After extraction, set the path variables there and prepare the short-cavity metadata with `python analysis/prepare_short.py "$X" "$W/portable_short"`. Run each training script in a separate Python process.

- **Long cavity.** Pretrain with `train_dispersion_inverse.py`. The physics runs start from the supplied 100,000-update checkpoint and continue for 100,000 updates with `train_dispersion_physics.py`.
- **Short cavity.** Pretrain with `train_second_dataset_inverse.py` for 200,000 updates. Continue from the prepared M0 checkpoint for 200,000 updates with `train_second_dataset_physics.py`.
- **M1** uses one label and one differentiable round trip per update. **M6b-C** averages the loss over compatible labels and uses 100 differentiable round trips every 100 updates.

## Test

To check the stored test results without training, run

```bash
python analysis/verify_evidence.py "$D"
python analysis/bootstrap.py "$D"
python case_replay/check_results.py "$D"
```

For fresh held-out evaluation, follow **Reproduce independent evaluation** in [TRAINING.md](TRAINING.md). Each model draws 50 configurations per target. Three independent noise initializations test each candidate.

## Run the cavity simulations

The frozen PyTorch solvers in `frozen_sources/` implement split-step propagation. The long cavity uses `long_cavity/laser_inv/simulator/dispersion_laser.py`. The short cavity uses the two-polarization solver in `short_cavity/four-meter-task-a-working/laser_inv/simulator/cnt_laser_torch.py`.

The commands below compile fields from the scalar settings in `case_replay/targets.json` and `templates.json`, infer configurations with the released M1 and M6b-C weights, and replay them on CPU. The last command compares the ranked outputs with measurements.

```bash
A="$W/recomputed/case_replay"
python case_replay/fields.py "$A"
for s in long short; do
  python case_replay/replay.py "$s" infer "$A" --input "$X/evaluation"
  python case_replay/replay.py "$s" replay "$A" --workers 4
done
python case_replay/rank.py "$A"
python case_replay/compare.py "$A" "$D/measured" "$W/recomputed/comparison"
```

For one propagation per cavity, append `--first-only` to the replay command. Run the full replay before ranking. Use a fresh output folder when changing a target.
