# Comparisons with published architectures

The manuscript reports seven comparison architectures trained from scratch
(including DSTMNet) and two foundation models fine-tuned from pretrained weights.

- The six available scratch-model adapters (ATCNet, Deep4Net, EEGConformer,
  EEGITNet, EEGNet, EEGSimpleConv) instantiate Braindecode model implementations
  rather than replacing them with generic networks. Validate the installed
  version and the 256-sample temporal input with
  `python -m scripts.validate_external --models ATCNet Deep4Net EEGConformer EEGITNet EEGNet EEGSimpleConv`.
  See [Braindecode model documentation](https://braindecode.org/stable/models/models_table.html).
- [BIOT](https://github.com/ycq091044/BIOT) and
  [LaBraM](https://github.com/935963004/LaBraM) require official weights.
  The original BIOT pretrained EEG checkpoints use bipolar montages and a
  200-Hz sampling convention. A 32-channel 128-Hz adaptation must be explicit;
  simply loading a differently shaped checkpoint or training a new encoder
  cannot establish the paper's pretrained comparison.
- [DSTMNet / UniEEG](https://github.com/UAVWangTao/UniEEG) requires the authors'
  implementation and its electrode-grid input transformation. Install the
  original source and expose a factory that returns the model including
  its input adapter.

For these last three, the manuscript does not supply the exact adaptation code,
configuration, upstream commit, or weights. The runner deliberately refuses
to silently substitute another architecture or silently initialize a pretrained
backbone randomly. The YAML `configs/external_baselines.yaml` is the integration
point. Each factory accepts keyword arguments
`n_chans, n_times, n_outputs, sfreq, channel_names, weights, **kwargs`, returns a
PyTorch module, and emits unnormalized class logits [B,K]. Input layout is BCT
by default; use `layout: BTC` when appropriate. For DSTMNet the factory should
implement the author's electrode-map transform internally, with the input
remaining the same EEG time series supplied to other models.

If you already have a compatible, adapted foundation checkpoint, the included
`src.models.external_adapter:adapted_braindecode` factory can use it with
`architecture: BIOT` or `architecture: Labram` and an explicit, inspected
list of classifier parameter prefixes. It verifies every nonclassifier tensor
strictly. It is not a conversion tool for incompatible channel embeddings.
Archive SHA-256 hashes, upstream git commit, exact constructor parameters,
adaptation code, and checkpoint provenance with the experiment.

Run the validation command before starting the expensive all-model experiment.
The primary C-MED experiments do not require the external architectures.
