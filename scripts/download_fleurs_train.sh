#!/usr/bin/env bash
# Pool adicional: split train de FLEURS es_419.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; RAW="$ROOT/data/raw"
hf download google/fleurs --repo-type dataset \
  --include "data/es_419/train.tsv" "data/es_419/audio/train.tar.gz" --local-dir "$RAW/fleurs"
out="$RAW/fleurs/audio_train"
[ -d "$out" ] || { mkdir -p "$out"; tar -xzf "$RAW/fleurs/data/es_419/audio/train.tar.gz" -C "$out" --wildcards '*.wav' --no-same-owner; }
echo OK
