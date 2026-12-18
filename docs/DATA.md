# Input data, alignment and sample IDs

## DEAP

The loader accepts the official Python-preprocessed pickles, 40 trials per
participant with 40 channels and 8,064 samples per trial at 128 Hz. It
keeps the first 32 EEG channels in the DEAP order, removes the first 384
pretrial samples (3 seconds), trims 2 seconds at each end of the stimulus
and extracts 55 windows with 256 samples and a 128-sample stride. No
additional bandpass or ICA is applied. Ratings at exactly 5 are high.

For paired experiments provide `data/raw/deap/trial_metadata.csv`.
Use `docs/deap_trial_metadata_header.csv` as the column schema.
`subject_id` is the integer 1–32; `trial_id` is the EEG Experiment_id/
preprocessed trial index (1-based), not chronological face-video order.
`stimulus_id` is the identity of the actual eliciting clip. The metadata
must map the official participant-ratings experiment ID to the official
presentation order, identify missing-video trials, and record the stimulus
onset seconds inside the video. The helper `build_deap_manifest` turns a
verified mapping into the expected manifest. A blank video path means no
face is available, not an invalid EEG recording.
Do not reset video time zero to EEG onset unless verified by synchronization.

## MAHNOB-HCI

Use `docs/mahnob_trial_metadata_header.csv` as the schema for
`data/raw/mahnob/trial_metadata.csv`. The loader accepts EEG BDF/EDF files
through MNE or NPY signals [samples, channels] with a channel-names file.
Set `subject_id` to the verified study's anonymized 1–27 identifier and
`trial_id` to a unique recording ID within that subject. The `emotion`
column must contain one of Disgust, Amusement, Joy, Fear, Sadness, Neutral,
following the original study's label mapping (not automatically guessed
from numeric XML attributes). Specify `stimulus_id` from the true clip.

`valid_start_s` and `valid_end_s` are seconds relative to the raw EEG
recording, based on the verified stimulus markers and usable EEG interval.
`video_valid_start_s` is the corresponding onset of that same usable EEG
interval relative to the frontal C1 video. On EEG-valid recordings, blank
`video_path` retains windows in the EEG-only set. Use `exclude_reason`
only for a whole recording that must be excluded from EEG (e.g., corrupted
recording); do not use it to mark missing faces. A valid interval shorter
than 16 seconds is excluded automatically. All 540 original subject × clip
rows, including exclusions, should be listed for an auditable count.

The EEG path filters the valid EEG interval at 0.5–40 Hz before the
fold-specific ICA, then resamples to 128 Hz, extracts the central 16-second
segment, removes 2-second margins and selects 11 windows. The early
window plan uses times in seconds relative to the valid EEG interval,
so face extraction and EEG extraction use the same physical time.
Channel names are matched case-insensitively to the DEAP order. Missing or
ambiguous channel names cause a failure; no interpolation is silently applied.

## Shared optional metadata

- `gender`: verified anonymized male/female label for demographic analysis.
  Do not infer gender from video images. Blank disables that analysis.
- `invalid_eeg_windows`: comma- or semicolon-separated zero-based window
  IDs for actual EEG artifact/synchronization exclusions, determined by
  the original preprocessing logs. Use CSV quoting for comma-separated lists.
  Empty means no externally flagged EEG window. Do not manipulate exclusion
  IDs to force a target count.
- `face_features`: optional path to genuine pre-extracted `npz` with
  `features` shape [N,10,650] and bool `frame_mask` [N,10]. Order must
  agree with all nominal planned windows, including windows later excluded.
  This permits exact reuse of offline features if the original feature
  extractor/MediaPipe landmark subset differs from this reconstruction.

With video instead of a feature file, the pipeline extracts 10 frames at
5 Hz per EEG window; the MediaPipe landmarks, geometric features and frozen
VGG16 GAP embedding give 650 values per frame. A window is paired when at
least six of ten frames have valid landmarks. Invalid frames are masked
in both facial attention pooling and cross-attention.

## Separation and traceability

The prepared manifest uses (Subject_ID, Trial_ID, Window_ID) as its
stable key. Window_ID is zero-based within each original trial. The trial
audit counts raw/valid trials and windows without multiplying by model, fold,
or seed. The full split is persisted in outputs. ICA fits real training-trial
samples only, separately for the Teacher when its training subset differs
from the Student. Scalers fit training windows only, clipping held-out
values with unchanged fitted statistics.

Set `ica.exclusions_file` to a JSON mapping such as
`{"teacher:1":[0,3],"student:1":[1]}` **only** if those component indices
are appropriate for the actual fitted ICA model and recorded original
component decisions. The supplied empty schema isn't an exclusion list.
Otherwise a documented heuristic selects components using a frontal proxy
and kurtosis on training data. The algorithm is deterministic with a fixed
seed, but is not a guarantee of matching the original artifact removal.

## Prediction file schema

`Dataset,Protocol,Model,Fold,Seed,Subject_ID,Trial_ID,Window_ID,Stimulus_ID,gender,has_face,y_true,y_pred,n_classes,prob_0,...,prob_K-1`

Every probability row must be finite, bounded in [0,1], sum to one, and give
the corresponding argmax as y_pred. No duplicate window key per run. Use
the exact same test sample IDs for comparisons. Teacher rows use only
valid paired samples (DEAP Fold 5 has no such evaluation rows). The full
and matched results are computed separately.

## Prediction-only deposit schema

One row represents an evaluated window in one model/fold/seed/protocol.
Required identifiers: Dataset, Protocol, Model, Fold, Seed, Subject_ID,
Trial_ID, Window_ID. Provide y_true and y_pred as zero-based integer class
indices, has_face as 0 or 1, n_classes, and prob_0 through prob_(K-1) as
calibrated or uncalibrated model probabilities (summing to one). Include
Stimulus_ID and gender only when authorized and necessary for the associated
diagnostics; these additional columns are not required for primary metrics.
The dataset label order is DEAP: HVHA, HVLA, LVHA, LVLA; MAHNOB-HCI: Disgust,
Amusement, Joy, Fear, Sadness, Neutral. Model identifiers use Teacher,
Student, EEG-only Baseline, or the exact external architecture names.
The primary protocol is named primary. No duplicate window key is allowed
within a model/fold/seed/protocol. For a complete paired comparison the
Teacher's predictions must cover the valid-face subset of the Student's and
EEG-only baseline's common held-out windows.
