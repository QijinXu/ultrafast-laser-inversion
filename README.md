# Multi-instance physics-informed diffusion for ultrafast laser parameter inversion

The model maps a temporal trace and an optical spectrum to candidate cavity configurations. Each configuration specifies the output-coupling ratio, two fibre lengths and pump power. DS and CS denote dissipative and conventional soliton pulses. The paths use `long` and `short` for DS and CS, respectively.

[Download the data and model weights from Google Drive](https://drive.google.com/file/d/1U7qrchkFBqE_sF4o4OwpofVGOalQiYsi/view?usp=sharing).

Archive SHA-256: `b19e94825467478962b8b5af2e419f3d1362a7fc560a2bdad441eb74e21316a8`.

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

[TRAINING.md](TRAINING.md) lists the commands for each cavity. After extraction, set the path variables there and prepare the CS metadata with `python analysis/prepare_short.py "$X" "$W/portable_short"`. Run each training script in a separate Python process.

- **DS.** Pretrain with `train_dispersion_inverse.py`. The physics runs start from the supplied 100,000-update checkpoint and continue for 100,000 updates with `train_dispersion_physics.py`.
- **CS.** Pretrain with `train_second_dataset_inverse.py` for 200,000 updates. Continue from the prepared M0 checkpoint for 200,000 updates with `train_second_dataset_physics.py`.
- **M1** uses one label and one differentiable round trip per update. **M6b-C** averages the loss over compatible labels and uses 100 differentiable round trips every 100 updates.

## Test

To check the stored test results without training, run

```bash
python analysis/verify_evidence.py "$D"
python analysis/bootstrap.py "$D"
python case_replay/check_compiler.py "$D/case_replay"
python case_replay/check_results.py "$D"
python analysis/manuscript/recalculate.py "$D" "$W/widths"
python analysis/manuscript/plot_widths.py "$W/widths" "$W/plots"
```

The held-out benchmark checks six errors. For Figs. 5 and 6, use the width tables in `runs/widths/`. The width script accepts an extracted `data/` folder or a ZIP with `data/` at the root. It supports both releases. For the archive with `cases_audit/curve_distance/`, the check also verifies all 20 manuscript CSV files. Use an empty output folder. It also checks the fitted CS temporal width against the saved samples.

- `Table_S12.csv` contains the eight configurations and their median relative width errors.
- `Fig5b.csv` and `Fig6b.csv` contain 100 candidates each. A match requires at least two stable runs out of three with both width errors at or below 5% in the same run.
- `counts.csv` separates the measured reference from the design target. DS bandwidth uses the two steep edges. CS bandwidth uses the resolution-matched spectral FWHM.
- `seed_results.csv` and `candidates.csv` contain separate columns for widths and curve errors.

For fresh held-out evaluation, follow **Reproduce independent evaluation** in [TRAINING.md](TRAINING.md). Each model draws 50 configurations per target. Three independent noise initializations test each candidate.

All 100 candidates per pulse type enter the width analysis. Configuration 1 in each figure is a simulated example selected after measurement by width agreement within the specified output-coupling subgroup. The measured traces and calibration values define the reference. The control curves are evaluated separately. These commands require only the code and the linked data archive.

## Run the cavity simulations

The frozen PyTorch solvers in `frozen_sources/` implement split-step propagation. The DS model uses `long_cavity/laser_inv/simulator/dispersion_laser.py`. The CS model uses the two-polarization solver in `short_cavity/four-meter-task-a-working/laser_inv/simulator/cnt_laser_torch.py`.

The commands below compile fields from the scalar settings in `case_replay/targets.json` and `templates.json`, generate configurations with the released M1 and M6b-C weights, and replay them on CPU. The last command compares all simulated outputs with the measured traces. Use the width script above for the manuscript panels and Supplementary Table S12.

```bash
A="$W/recomputed/case_replay"
python case_replay/fields.py "$A"
for s in long short; do
  python case_replay/replay.py "$s" infer "$A" --input "$X/evaluation"
  python case_replay/replay.py "$s" replay "$A" --workers 4
done
python case_replay/rank.py "$A"
python case_replay/compare.py "$A" "$D/measured" "$W/recomputed/curve_distance"
```

For one propagation per cavity, append `--first-only` to the replay command. Run the full replay before ranking. Use a fresh output folder when changing a target.
