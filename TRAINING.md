# Training, propagation and evaluation

Use the environment and variables in README.md. The frozen trees are separate Python roots. Run each command as its own process. The historical snapshots include imported support modules for earlier tasks. The entry points below select the configurations used in this study.

## Extract the data

Run the extraction once in an unused directory. The release unpacks the training archives and the evaluation archive separately.

```bash
python analysis/check_data.py "$D" --unpack "$X"
# For an existing extraction use this check instead
# python analysis/check_data.py "$D" --existing "$X"
L="$X/long"
S="$X/short/04_结果/formal_main_20261017T1225Z"
B="$W/portable_short"
F="$PWD/frozen_sources"
U="$F/short_cavity/four-meter-task-a-working"
V="$F/short_cavity/second_physics_tail_v1"
P="$D/formal/parents/long/edm.step_100000.pt"
```

### CS input paths

The source manifest recorded an absolute path to a range-gate file. The public manifest points to the adjacent copy and removes a working-directory reference from the gate. These two path changes create a new manifest digest. The published case records, curves, archived labels, cached fields and checkpoints retain their original contents. To retrain or re-evaluate with the strict original CS loader, generate derived working copies of the dependent metadata.

```bash
python analysis/prepare_short.py "$X" "$B"
python analysis/verify_training_inputs.py long "$X" "$D"
python analysis/verify_training_inputs.py short "$X" "$B"
```

The converter is limited to the exact release fingerprints. It verifies 4,307 steady fields, the capped compatibility file, the test manifest and all 20 published CS checkpoint identities. It writes only to a new directory. Updated references in the copies point to the sanitized manifest, derived M0 and compatible labels. It compares tensors exactly after serialization and saves the mapping in `provenance.json`. Historical results, Table S11 and the specification replay always use the unaltered evaluation archive. The two loader checks do not change the model.

## Recreate the training runs

The following commands describe training, separate from the quick checks. They are computationally expensive. Use a new run directory and a suitable GPU. The supplied weights allow evaluation without retraining. A fresh run may differ because of hardware, library builds, initialization and sampling. The checkpoint inventory defines the step used for each reported model.

The DS model uses the archive from `long_data` (design commit 69f8403). The pretraining source is in `long_pretrain`. M0 uses 200,000 updates. The continuation experiments start at step 100,000 with a fresh Adam optimizer at 0.0001 and one observation per update. The commands use the archived script defaults for the long-cavity seeds where launch state was unavailable. The original 100,000-step parent is supplied separately.

```bash
python "$F/long_pretrain/scripts/train_dispersion_inverse.py" \
  --dataset-dir "$L" --output-dir "$W/l_base" --model-type edm \
  --updates 200000 --batch-size 32 --seed 20260923 --device cuda
python "$F/long_single_instance/scripts/train_dispersion_physics.py" \
  --dataset-dir "$L" --checkpoint "$P" --output-dir "$W/l_M1" \
  --updates 100000 --physics-every 1 --tail-round-trips 1 --device cuda
python "$F/long_multi_instance/scripts/train_dispersion_physics.py" \
  --dataset-dir "$L" --checkpoint "$P" --output-dir "$W/l_M6b-C" \
  --updates 100000 --supervision compatible --compatible-strategy C \
  --compatible-labels "$D/formal/long_compatible_labels.json" \
  --physics-every 100 --tail-round-trips 100 --device cuda
```

The CS model starts from the 200,000-step M0 model and retains the Adam state at 0.001. Continuations use another 200,000 updates and a batch of 32. The original simulator is used for forward evaluation. The training version changes the lower bound inside the ASE square root. The trainer compares the two source files before allowing this extension. `B/cache` holds the complete set of positive training fields.

```bash
python "$U/scripts/train_second_dataset_inverse.py" \
  --dataset-dir "$S" --output-dir "$W/s_base" --model-type edm \
  --updates 200000 --batch-size 32 --seed 20261019 --device cuda
python "$V/scripts/train_second_dataset_physics.py" \
  --dataset-dir "$S" --cache-dir "$B/cache" --base-checkpoint "$B/M0.pt" \
  --frozen-simulator "$U/laser_inv/simulator/cnt_laser_torch.py" \
  --output-dir "$W/s_M1" --physics-every 1 --tail-round-trips 1 \
  --updates 200000 --batch-size 32 --seed 20261019 --device cuda
python "$V/scripts/train_second_dataset_physics.py" \
  --dataset-dir "$S" --cache-dir "$B/cache" --base-checkpoint "$B/M0.pt" \
  --frozen-simulator "$U/laser_inv/simulator/cnt_laser_torch.py" \
  --output-dir "$W/s_M6b-C" --compatible-labels "$B/labels.json" --strategy C \
  --physics-every 100 --tail-round-trips 100 --updates 200000 \
  --batch-size 32 --seed 20261019 --device cuda
```

| Models | Supervision | Interval in updates | Differentiable trips per call |
| --- | --- | ---: | ---: |
| M0 | Paired label | off | 0 |
| M1, M6c | C1 | 1 | 1 |
| M2, M6b | S100 | 100 | 100 |
| M3, M6d | S10 | 10 | 10 |
| M6a | Multi-instance only | off | 0 |

The suffixes A–D denote uniform label sampling, hierarchical sampling, mean set loss and compatibility-weighted set loss. Use the same strategy and paired interval/tail arguments for each physical M6 variant. M6a uses the DS multi-instance trainer with `--physics-every 0`, or `$U/scripts/train_second_dataset_multisupervision.py` for CS. Use a separate output folder per model. The DS M2 and M3 results refer to steps 120,000 and 160,000. For all 40 endpoint identities see `source_tables/Table_S11_checkpoint_provenance.csv`. The archived schedule, optimizer counters and source evidence are recorded in `cases_audit/splits`.

## Reproduce independent evaluation

The frozen benchmark generates 50 configurations for each of 50 targets, then uses three cold starts per proposal. One model on one pulse type therefore requires up to 7,500 simulator calls. Use the saved ledgers for a fast statistical check. The following full example evaluates M1 on both pulse types.

```bash
python "$F/long_cavity/scripts/evaluate_dispersion_candidates.py" \
  --dataset-dir "$L" --checkpoint "$X/evaluation/checkpoints/long/M1/edm.step_200000.pt" \
  --manifest "$D/formal/test_manifest_50_long.json" --output-dir "$W/eval_l_M1" --device cuda
python "$U/scripts/evaluate_second_dataset_candidates.py" \
  --dataset-dir "$S" --checkpoint "$B/M1.pt" --manifest "$B/test.json" \
  --output-dir "$W/eval_s_M1" --device cuda
```

Use a machine with Linux and CUDA for the timing reproduction. The timed interval ends before independent propagation. Its values exclude training and construction of the experimental cavity.

```bash
python analysis/benchmark_inference.py --project "$X/evaluation" --dataset "$L" \
  --index "$X/evaluation/formal_run_index.json" --manifest "$D/formal/test_manifest_50_long.json" \
  --release "$F/long_cavity" --out "$W/timing" --device cuda:0
```

### Selected diagnostics

```bash
python analysis/check_gradients.py long "$F/long_cavity" "$W/long_gradients.csv"
python analysis/check_gradients.py short "$V" "$W/short_gradients.csv"
PYTHONPATH="$F/long_cavity" python analysis/replay_fig2b.py "$L" \
  "$X/evaluation/ledgers/long/M1/observation_0000_21ca56e47eb4e9b86368-23202.json" "$W/fig2b.json"
python analysis/replay_fig2c.py "$X/evaluation/ledgers/short/M6c-A/observation_0031_a879e78bc38de25d822951d2c83c0f7c1ce2fa6af20bed84d1a24d1d0d7646e2.json" "$U" "$W/fig2c"
```

The Fig. 2b script uses CUDA. The Fig. 2c script regenerates the additional example at candidate index 18 on CPU. The other displayed curves and their seed checks are in the linked data archive. The derivative check compares local derivatives on fixed solver branches. It is independent of the training loss.

