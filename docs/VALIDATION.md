# Packaging validation

All 11 automated tests passed on CPU in the packaging environment with
PyTorch 2.5.1+cpu. The commands were:

```bash
python -m compileall -q src scripts tests
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg python -m unittest discover -s tests -v
```

The tests cover label permutation, metrics/figures, paired statistics,
training-only scaling, preprocessing, trial-disjoint identity probing,
subject splits, reporting, balanced sampling, model forward/backward and
masked distillation loss, and a small end-to-end training run of Teacher,
Student and EEG-only baseline. The latter runs one epoch per model using
temporary synthetic signals and temporary facial-feature arrays solely as
software test fixtures. The reporting test also uses temporary fixtures.
These fixtures, model weights, predictions and test-generated outputs are
not deposited as experimental artifacts.

No original EEG/video data, aligned metadata, original checkpoints or original
prediction files were available for the independent reproduction of the
manuscript results. The actual DEAP/MAHNOB-HCI training jobs, real video VGG16
feature extraction, GPU timing and all external baseline adaptations have
not been validated against the original experiments. This is a tested
reconstruction of the documented methods, not a verification of the paper's
reported empirical results.

The existing manuscript tables and aggregate figures are archived under
`reference/` with their provenance; empirical outputs must be generated from
real data or imported from verified original predictions.

Before public deposition, review the data-use agreements, provide the real
dataset metadata and external-model integrations, execute the full pipeline,
check the quantitative comparisons, and archive the verified original or
reproduced outputs with the split manifests and model/checkpoint provenance.

## Reviewer deposit supplement validation

The updated package passed all 12 tests (CPU PyTorch 2.5.1+cpu).
Added checks exercise the prediction-only recomputation script on temporary
software fixtures, verify static split CSV coverage and DEAP Teacher internal
validation, and verify that the deposit audit fails on missing artifacts.
The reconstructed training loop was tested again after matching the
manuscript's explicitly specified optimizer schedule, weight decay and
dropout settings. The original prediction files and Student checkpoints
remain unavailable; none were synthesized or included as research outputs.
