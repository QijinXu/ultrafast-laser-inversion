# Physics-informed diffusion model-driven multi-configuration parameter inversion for ultrafast pulsed lasers

This repository accompanies the two-cavity study by Qijin Xu, Wei Du, Jianqing Liang, Tao Zhu, Chenghao Fang and Jiye Liang. It contains source code. Download the companion data archive separately for archived weights, simulations, measured traces and plot data. The six-error held-out benchmark and the specification examples answer different questions.

## Start here

Extract the code and data as sibling directories named `code` and `data`. Keep `data` read-only. Work in a new directory for generated results. The examples use Bash, Python 3.12 and a short local path. Windows users can substitute absolute paths for the shell variables.

```bash
cd code
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
D="$(cd ../data && pwd)"
W="$PWD/runs"
X="$W/extracted"
A="$W/recomputed/case_replay"
mkdir -p "$W"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

For CPU-only use install the CPU wheel of PyTorch 2.4.1 first. For training choose the wheel appropriate to the CUDA installation. The original replay used CPython 3.9, PyTorch 2.4.1+cu121 in CPU mode, NumPy 2.0.2 and SciPy 1.13.1. Plot export was checked with Matplotlib 3.10.0 and lxml 5.3.0. A separate Windows CPU run used Python 3.12 and PyTorch 2.4.1+cpu. Use bundled source trees directly and keep their byte content intact. Do not install a different copy of `laser_inv`. Use the normal Python interpreter with assertions enabled. Only load trusted model files after checking the archive and per-file hashes.

## Verify the reported values without training

```bash
python analysis/check_data.py "$D"
python analysis/verify_evidence.py "$D"
python analysis/bootstrap.py "$D"
python case_replay/check_compiler.py "$D/case_replay"
python case_replay/check_results.py "$D"
python case_replay/bench_control.py "$D" "$W/control"
```

- `check_data` verifies the deposit manifest. Run `sha256sum -c SHA256SUMS` in the code root on Linux for the source manifest.
- `verify_evidence` checks 40 checkpoint identities and 2,000 observation records. It verifies the displayed Fig. 2 candidates, Table S11 totals and the distribution summaries in Table S14. `bootstrap` reproduces the two recorded cluster-paired intervals with 20,000 resamples, treating the observation groups as the sampling units.
- `check_compiler` places the compiler and its two JSON input files in an isolated directory. The test reconstructs the complex fields and verifies both target pairs. Measured arrays enter only the later comparison.
- `check_results` recomputes the two target rankings before reading either instrument pair. It checks 600 replay records, eight displayed configurations and the four plotted pairs for each system. `bench_control` separately checks three archived records at the documented long-cavity setting.
- [TRAINING.md](TRAINING.md) gives the extraction, loader, training and evaluation commands. Neither retraining nor GPU propagation is required for the checks above.

## Rebuild the numerical plots

```bash
python analysis/fig2_instances.py "$D" "$W/fig2_instances"
python analysis/plot_benchmarks.py "$D" "$W/benchmark_plots"
python case_replay/plot_cases.py "$D" "$W/case_plots"
python case_replay/update_figures.py "$D/figures/Templates" "$D" "$W/case_plots" "$W/ppt"
```

The first command selects the seven Fig. 2a training examples and recalculates the individual errors. Three markedly different curves were selected for illustration. The next two commands produce the numerical plot layers for Figs. 2–6 and Supplementary Figs. S2–S5. The last command rebuilds the two single-slide PPTX files from the supplied layout templates. It preserves the shapes in panels 5a and 6a. Open the copies in PowerPoint and use PDF export for the final layout. Figure 1 and Supplementary Fig. S1 are conceptual diagrams. The data archive includes the final PDFs and source arrays for numerical comparisons.

## Regenerate the specification cases from the weights

Use an empty output directory for each experiment. Run the extraction command once. The dataset archive contains UTF-8 member names.

```bash
python analysis/check_data.py "$D" --unpack "$X"
python case_replay/fields.py "$A"
for s in long short; do
  python case_replay/replay.py "$s" infer "$A" --input "$X/evaluation"
done
python case_replay/replay.py long library "$A" --input "$X/long"
python case_replay/replay.py short library "$A" --input "$X/short/04_结果/formal_main_20261017T1225Z"
for s in long short; do
  python case_replay/replay.py "$s" replay "$A" --workers 4
done
python case_replay/rank.py "$A"
python case_replay/compare.py "$A" "$D/measured" "$W/recomputed/comparison"
python case_replay/plot_cases.py "$W/recomputed" "$W/recomputed/plots"
python case_replay/update_figures.py "$D/figures/Templates" "$W/recomputed" "$W/recomputed/plots" "$W/recomputed/ppt"
```

The full replay is expensive. To run one propagation, add `--first-only` to the replay command. Run the full command in the same folder to resume. Ranking requires all 300 records per system. The script checks prior hashes and keeps identical completed records. Use the frozen `data/case_replay` outputs for exact audit results. Platform-dependent floating-point kernels can alter inferred continuous coordinates and long propagation paths.

1. `case_replay/targets.json` transcribes the widths, reference wavelengths and phase or receiver settings from panels 5a and 6a. `templates.json` fixes additional shape assumptions. The long field uses an asymmetric high-order spectral envelope and chirp. The short field uses two polarization components with a receiver projection. The widths do not identify a unique field. Supplementary Notes 9–11 give the formulas, instrument processing and sensitivity analysis.
2. `infer` loads the original M1 and M6b-C checkpoints. Each draws 50 settings per system with 18 sampling steps. `library` sorts stable training examples by the sum of the two mean absolute errors for panel b. It does not feed a training trace into the field compiler.
3. `replay` propagates all proposals independently from three noise seeds. `rank` orders eligible configurations by the larger of the two median relative shape errors. The target leaders are M1 #20 and M1 #42. Candidate numbers are one-based. The ledger also includes the zero-based index.
4. Only now does `compare` read the measured traces and known settings. It identifies M6b-C #25 and M1 #43 as the retrospective matches shown as configuration 1 in each figure. Configuration 2 leads each target ranking. Configurations 3 and 4 show additional separated settings. These IDs do not establish what was built before the measurements.

For Supplementary Note 11 use the same weights and the 3,200 stable long-cavity training curves.

```bash
python case_replay/sensitivity.py "$X/long" "$A/long"
python case_replay/profile_inference.py "$A/long/template_sensitivity.json" "$X/evaluation" "$A/long/profiles"
python case_replay/envelope_draws.py "$A/long/shape_draws" "$X/evaluation"
```

See [TRAINING.md](TRAINING.md) for the two historical propagation implementations and model schedules. `frozen_sources/file_index.json` identifies the source snapshots used alongside the deposited artifacts.

