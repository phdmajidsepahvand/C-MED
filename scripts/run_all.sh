#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE="${DEVICE:-cuda}"
OUT="${OUT:-outputs}"
# Fail early if any required external comparison model is not configured.
python -m scripts.validate_external
for data in deap mahnob; do
  cfg="configs/$data.yaml"
  if [[ ! -f "data/processed/$data/manifest.csv" ]]; then
    python -m scripts.preprocess --config "$cfg" --device "$DEVICE"
  fi
  python -m scripts.train_all --config "$cfg" --mode primary --device "$DEVICE" --out "$OUT" --resume
  python -m scripts.train_all --config "$cfg" --mode ablations --device "$DEVICE" --out "$OUT" --resume
  python -m scripts.train_all --config "$cfg" --mode controls --device "$DEVICE" --out "$OUT" --resume
  python -m scripts.train_all --config "$cfg" --mode sensitivity --device "$DEVICE" --out "$OUT" --resume
  python -m scripts.train_all --config "$cfg" --mode loso --device "$DEVICE" --out "$OUT" --resume
done
# This step requires official baseline packages, pretrained weights and adapter configuration.
python -m scripts.train_all --config configs/mahnob.yaml --mode external --device "$DEVICE" --out "$OUT"
python -m scripts.cross_dataset --device "$DEVICE" --out "$OUT"
python -m scripts.consistency_check --out "$OUT" --strict
python -m scripts.generate_tables --out "$OUT"
python -m scripts.generate_figures --out "$OUT"
