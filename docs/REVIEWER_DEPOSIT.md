# Reviewer 1, Comment 2: release materials

## Included here

- Explicit primary subject-to-fold assignment CSVs under splits/ and script
  export_subject_splits.py. The source of these plans is the revised manuscript
  and configuration, not the original execution logs.
- Code and configuration for the reconstructed C-MED methods, available
  comparison-model adapters, diagnostics and statistical analysis.
- Independent prediction-only recomputation script
  scripts/recompute_primary.py, which does not require EEG/video data.
- Reference manuscript tables and aggregate figures, kept apart from empirical
  results. Reference tables may contain external published values; this project
  does not purport to supply those third-party papers' original predictions.

## Required original materials

The original experiment artifacts were not available during package creation.
The released experimental predictions should be the real held-out predictions
behind the performance/per-class/ablation tables, including the matched
Teacher subset. The original Stage A/Stage B model checkpoints, selected
baseline architecture/optimization configurations, preprocessing metadata and
run assignments should also accompany the appropriate release. In particular,
provide the 25 selected Student checkpoints for each five-fold/five-seed
dataset reported as such, with provenance metadata. DEAP Teacher evaluation
has 20 runs; training may still occur in Fold 5 for distillation.

Store genuine data at outputs/predictions and genuine selected Student weights
at outputs/checkpoints/<Dataset>/primary/Student/fold_XX/seed_YYYY.pt,
or at a separately archived permanent artifact location with recorded hashes
and an explicit link in the release. Import existing predictions using
scripts.import_predictions; required columns and label order are defined by
docs/DATA.md, src/data/schema.py, src/eval/outputs.py and the inference writer.
Do not infer individual outputs from the paper's summary metrics.

## Review and archive the completed release

From the repository root:

```bash
python -m scripts.audit_deposit
python -m scripts.consistency_check --strict
python -m scripts.recompute_primary
python -m scripts.generate_figures
```

The recomputation script reads predictions only and yields CSV/LaTeX overall,
per-class and matched results plus ablation metrics if present. Use the
actual fold-and-seed logs, source-code version and original metadata to resolve
any mismatches with the manuscript. A successful structural audit is not proof
of original experimental provenance and does not establish a DOI.

Inspect every target table, confirm that all internal rows are covered, record
the verified artifact hashes and ensure dataset access/consent terms permit
sharing subject-level prediction identifiers. Keep raw restricted datasets
out of the public GitHub repository. The default .gitignore excludes model
weights and predictions; intentionally deposit the validated artifacts via an
authorized permanent archive/release and include its retrieval instructions.

When all results and authors' publication permissions have been verified,
create a tagged release in the intended GitHub repository and archive the
release and associated approved experimental artifacts in a DOI-issuing
repository such as Zenodo. Record the assigned DOI, actual release tag and
code version in the manuscript and response letter. This package has not been
published on GitHub or archived with a DOI.
