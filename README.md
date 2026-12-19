# C-MED — EEG emotion recognition with cross-modal distillation

Research implementation of the revised manuscript **Distilling Facial Emotional
Cues into EEG Representations for Subject-Independent Emotion Recognition**.
The code reconstructs the documented method and experimental protocol; it is
not the undisclosed original training repository and does not assert numerical
replication. All newly generated tables, curves, matrices and statistics are
computed from the actual per-window predictions produced or imported into
this repository. No empirical outputs are simulated to match manuscript numbers.

## Quick start

Python 3.11 is recommended. Run commands from the repository root. Obtain DEAP
and MAHNOB-HCI from their official providers under their respective data-use
terms; no raw EEG, facial recordings, identifiers mapping real participants,
or pretrained weights are redistributed here.

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Install the CUDA-specific compatible PyTorch/torchvision builds for your GPU
as documented by [PyTorch](https://pytorch.org/get-started/locally/).
VGG16 ImageNet weights are obtained through torchvision (or its local cache).
For published comparison model adapters, install
`pip install -r requirements-baselines.txt` and follow
[docs/BASELINES.md](docs/BASELINES.md).

### Data and metadata

- DEAP: extract `data_preprocessed_python/s01.dat ... s32.dat` beneath
  `data/raw/deap/`; only the creators' Python-preprocessed EEG data are loaded.
  The .dat files are pickles: use trusted official files only.
- MAHNOB-HCI: extract the licensed sessions underneath `data/raw/mahnob/`.
  Use BDF/EDF files or NPY signals (samples × channels) with a channel-name file.
  Configure the true valid stimulus EEG interval, actual emotion label and
  video alignment in the trial manifest. Do not infer labels from filenames.
- See [docs/DATA.md](docs/DATA.md) for all metadata columns and audit rules.
- Subject IDs are the paper's anonymized 1–32 / 1–27 IDs; use a verified mapping
  from original dataset subject identifiers. Keep any re-identification map
  private.

```bash
# Optional helpers for organizing the official metadata (not fabricated mappings):
python -m scripts.build_deap_manifest --mapping deap_verified_mapping.csv
python -m scripts.inspect_mahnob_sessions

# Offline frame extraction + EEG preprocessing
python -m scripts.preprocess --config configs/deap.yaml --device cuda
python -m scripts.preprocess --config configs/mahnob.yaml --device cuda

# First check a genuine small training run (fold 1, seed 13, two epochs).
# Use a separate output directory so short runs never contaminate the full experiment.
python -m scripts.train_all --config configs/deap.yaml --folds 1 --seeds 13 --epochs 2 --out outputs_smoke --device cuda
```

The `--eeg-only` preprocessing flag supports genuine EEG-only experiments
without facial inputs. It cannot be used for a Teacher/Student distillation
run; use `--models "EEG-only Baseline"` in that case.

## Full experiments

```bash
# Run main comparisons, five folds, five seeds:
python -m scripts.train_all --config configs/deap.yaml --mode primary --device cuda
python -m scripts.train_all --config configs/mahnob.yaml --mode primary --device cuda

# Each stage uses the same primary fold/seed schedule:
python -m scripts.train_all --config configs/deap.yaml --mode ablations --device cuda
python -m scripts.train_all --config configs/deap.yaml --mode controls --device cuda
python -m scripts.train_all --config configs/deap.yaml --mode sensitivity --device cuda
python -m scripts.train_all --config configs/deap.yaml --mode loso --device cuda

# Repeat the four stages for configs/mahnob.yaml.
# MAHNOB-HCI independent comparison models:
python -m scripts.validate_external
python -m scripts.train_all --config configs/mahnob.yaml --mode external --device cuda
python -m scripts.cross_dataset --device cuda

# Orchestrate everything (requires all verified external adapters/weights):
bash scripts/run_all.sh
```

`--folds 1 2` and `--seeds 13 42` select runs explicitly. The configured seeds
are 13, 42, 123, 777 and 2024. The full pipeline is computationally intensive:
25 primary runs per model/dataset, additional ablation and sensitivity runs,
and 32/27 LOSO folds. All models use validation Macro-F1 checkpoint selection;
test results are never used to tune them. The 25-run schedule shares subjects
across folds and seeds, and is not 25 independent subject cohorts.

For resumption, `--resume` reloads the same named Teacher/Student/baseline
checkpoint and checks its configuration; use a fresh output directory when
changing data, split, or code. A new prepared data directory is required when
changing the raw trial manifest. Fold-specific ICA and scaling are cached;
shared EEG/face arrays are memory-mapped. Keep ample disk space for offline
features, fold caches and checkpoints (tens of GB or more for all experiments).

## Outputs and reproducibility

```bash
python -m scripts.consistency_check --out outputs --strict
python -m scripts.generate_tables --out outputs
python -m scripts.generate_figures --out outputs
python -m scripts.compare_reported --out outputs
python -m scripts.preprocessing_figures --config configs/mahnob.yaml --subject 1 --trial YOUR_VERIFIED_TRIAL_ID
```

The strict integrity check expects complete primary runs for all models on both
datasets. For an explicitly partial experiment, omit `--strict` and use
`generate_tables --allow-incomplete`. Never describe partial runs as the final
manuscript results.

- `outputs/predictions/<Dataset>/<Protocol>/<Model>/fold_XX/seed_YYYY.csv`:
  one row for every actual prediction, with dataset, protocol, model, fold,
  seed, subject/trial/window key, stimulus ID, true and predicted labels,
  face-validity flag and each class probability.
- `outputs/checkpoints/`: selected model weights, training histories,
  validation metrics, actual parameter counts and runtime/head timing.
- `outputs/splits/`: actual outer and Teacher subject manifests.
- `outputs/embeddings/`: 256-dimensional frozen test embeddings for probing.
- `outputs/probe_predictions/`: probe test labels and predictions.
- `outputs/tables/`: per-run metrics, mean ± sample SD, class supports,
  per-class recall, matched Teacher/Student/baseline metrics, controls,
  LOSO, sensitivity, transfer, demographics, bootstrap/permutation results,
  subject-identity probing, computational costs, consistency reports,
  CSV and LaTeX.
- `outputs/figures/`: empirical row-normalized confusion matrices, raw-count
  matrices in JSON, macro ROC curves and AUC summaries, and representative
  EEG/spectrogram/PSD outputs.
- `reference/`: explicitly separated archival manuscript tables, reported
  counts and aggregate figures. Not newly computed experimental results.

If genuine original per-sample predictions are already available, import them
instead of claiming that a retraining run produced them:
`python -m scripts.import_predictions --file PATH_TO_VERIFIED_PREDICTIONS.csv`.
The importer requires the canonical schema and probability columns; it does not
reverse-engineer predictions from averages. Probe/embedding analysis requires
the matching original embeddings and sample indices.

## Method and coverage

| Manuscript experiment | Implementation |
|---|---|
| DEAP 4-class valence/arousal, threshold ≥5 | `data/deap_loader.py` |
| MAHNOB-HCI six emotion classes | `data/mahnob_loader.py` |
| Filtering, fold-specific ICA, 128 Hz resampling, margins, 2 s/1 s windows | `preprocessing/eeg.py`, `pipeline.py` |
| 68 landmarks, EAR/MAR, VGG16, valid-face masking | `preprocessing/face.py` |
| 256 temporal EEG tokens, 10 facial tokens, eight attention heads, rank-32 bilinear interaction | `models/` |
| Supervised symmetric cross-modal contrastive loss | `losses/sef_ca.py` |
| Distillation with valid-face mask, temperature 4, α=0.6 | `losses/kd.py` |
| Teacher and Student independent train-fitted preprocessing; DEAP Fold 1 internal validation | `data/splits.py`, `preprocessing/pipeline.py`, `train/runner.py` |
| Main models, ablations, label permutation, same-label face shuffling, stimulus-disjoint folds, sensitivity | `train/runner.py`, `scripts/train_all.py` |
| Frozen-encoder bidirectional transfer, neutral handling | `eval/cross_dataset.py` |
| LOSO, identity probing, separability, demographic analysis, robustness, statistics | `eval/` |
| Full prediction export, actual normalization checks, table/figure regeneration | `scripts/` |

### Reconstruction decisions and verification status

The paper does not disclose every layer width, exact number of EEG convolution
blocks, complete landmark-index list, exact artifact thresholds, original
ICA component decisions or all baseline constructor/weight adaptation
settings. This repository implements the documented equations and input/output
shapes, with explicit defaults for these decisions: three temporal convolution
blocks, hidden width 256, kernel 7, a 34-unit Student hidden classification
layer, a 68-point landmark subset, and a deterministic training-only ICA
component-selection proxy. The reconstructed model's parameter counts are
measured from its tensors; they are not padded or altered to equal the
paper's counts. Replace these defaults with the archived original code or
configuration if exact parameter-count and numerical reproduction are required.

The exact valid-trial/invalid-window exclusions and video alignment need the
original metadata, especially MAHNOB-HCI's incomplete recordings and the
EEG/synchronization failures. The implementation uses the supplied audited
exclusion list rather than forcing counts. It reports observed versus
manuscript counts. The LOSO validation subject schedule and stimulus-group
schedule are deterministic reconstruction choices where the exact original
assignments were not provided. The robustness operator uses zero-padded
temporal shifts and Gaussian noise without post-hoc clipping. The same-label
face-shuffling control uses only training windows, enforces different
participants and retains the mismatching in the KD training path.

The original datasets, aligned trial metadata, trained checkpoints, and
per-sample prediction files were not present when this reconstruction was made.
The actual model training runs therefore have not been independently repeated.
The package includes automated tests for splits, preprocessing, train-only
scaling, label permutation, metrics, matched comparisons and probing, plus
PyTorch forward/backward tests to execute after installing PyTorch. The
verification report in `docs/VALIDATION.md` records tests executed in the
packaging environment and any skipped dependencies.

The official comparison models BIOT, LaBraM and DSTMNet require the verified
upstream adapters and pretrained weights where applicable. These are not
bundled, and the runner fails rather than substituting a generic network.
Consult [docs/BASELINES.md](docs/BASELINES.md).

## Publication and licensing

The code is a research reproducibility package. Confirm that you have the
right to publish the authors' original results, data, and third-party code or
weights before creating a public GitHub repository. Set the repository license
appropriate to your institution and collaborations. The included gitignore
excludes raw data, recordings, caches, predictions, and model weights by
default. Deposit only consent-compliant, de-identified genuine predictions
and allowed artifacts through your chosen archival repository.

## Reviewer deposit utilities

See [docs/REVIEWER_DEPOSIT.md](docs/REVIEWER_DEPOSIT.md) for the release checklist.
The `splits/` directory contains the configured subject assignment CSVs.
`python -m scripts.recompute_primary` rebuilds internal primary, class-level
and matched results from the actual predictions alone, without raw EEG,
video or embeddings. `python -m scripts.audit_deposit` inventories checkpoint
and prediction artifacts with SHA-256 checksums and reports missing runs and
incomplete external adapters. Both commands require real artifacts for a
complete analysis/deposit. They do not generate or infer predictions or weights.
The revised reconstruction also explicitly sets the manuscript's weight
decay (1e-4), cosine schedule (minimum learning rate 1e-6), and encoder/MLP
dropout (0.2/0.3); the exact original model layout remains unverified.

## Permanent Archive

Version: v3

DOI: https://doi.org/10.5281/zenodo.25409633
