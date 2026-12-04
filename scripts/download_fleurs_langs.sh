#!/usr/bin/env bash
# Fase 2 (F5): FLEURS train + dev + test de otros idiomas (el pool de selección, como en español). Uso: scripts/download_fleurs_langs.sh en_us fr_fr ...
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for L in "$@"; do
  RAW="$ROOT/data/raw/fleurs_$L"
  mkdir -p "$RAW"
  hf download google/fleurs --repo-type dataset \
    --include "data/$L/*.tsv" "data/$L/audio/train.tar.gz" "data/$L/audio/dev.tar.gz" "data/$L/audio/test.tar.gz" \
    --local-dir "$RAW"
  for split in train dev test; do
    out="$RAW/audio_$split"
    if [ ! -d "$out" ]; then
      mkdir -p "$out"
      tar -xzf "$RAW/data/$L/audio/$split.tar.gz" -C "$out" --wildcards '*.wav' --no-same-owner
    fi
  done
  echo "OK $L"
done
