#!/usr/bin/env bash
# Descarga los datos crudos. Requiere `hf` (huggingface_hub CLI) autenticado.
# FLEURS es_419 (dev + test) y ESC-50 (mirror parquet ashraq/esc50).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW/fleurs" "$RAW/esc50"

hf download google/fleurs --repo-type dataset \
  --include "data/es_419/dev.tsv" "data/es_419/test.tsv" \
            "data/es_419/audio/dev.tar.gz" "data/es_419/audio/test.tar.gz" \
  --local-dir "$RAW/fleurs"

hf download ashraq/esc50 --repo-type dataset --include "data/*.parquet" \
  --local-dir "$RAW/esc50"

# Extraer en directorios propios (datos no confiables: sólo audio .wav)
for split in dev test; do
  out="$RAW/fleurs/audio_$split"
  if [ ! -d "$out" ]; then
    mkdir -p "$out"
    tar -xzf "$RAW/fleurs/data/es_419/audio/$split.tar.gz" -C "$out" --wildcards '*.wav' --no-same-owner
  fi
done
echo "OK"
