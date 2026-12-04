#!/usr/bin/env bash
# Cadena nocturna sobre dev ampliado. Cada paso registra su log y la cadena sigue aunque uno falle.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; L=results/logs
exec 9>results/logs/overnight.lock; flock -n 9 || { echo "ya hay una cadena en marcha"; exit 1; }
[ -d results/explanations/dev_large-v3 ] && [ ! -d results/explanations/dev_large-v3_first60 ] && \
  mv results/explanations/dev_large-v3 results/explanations/dev_large-v3_first60
step() { local name=$1; shift; echo "[$(date +%H:%M)] $name" >> $L/overnight.log
  "$@" > $L/$name.log 2>&1 && echo "[$(date +%H:%M)] $name OK" >> $L/overnight.log || echo "[$(date +%H:%M)] $name FALLÓ" >> $L/overnight.log; }
step label_dev_large    $PY scripts/build_dataset.py label --split dev --model openai/whisper-large-v3 --tag _large-v3
step label_dev_extra    $PY scripts/build_dataset.py label --split dev --model openai/whisper-large-v3 --tag _large-v3 --extra
step label_dev_small    $PY scripts/build_dataset.py label --split dev --model openai/whisper-small
step shapley_dev        $PY scripts/shapley_all.py --split dev --tag _large-v3
step detector_fit       $PY scripts/detector.py fit --split dev --tag _large-v3
step vad_dev            $PY scripts/vad_baseline.py --split dev
step explanations_dev   $PY scripts/run_explanations.py --tag _large-v3 --ig-steps 64 --ig-per-role "hallucinated=4,twin=4,real_clean=1"
step analyze_dev        $PY scripts/analyze_dev.py
step sanity_dev         $PY scripts/sanity_checks.py --n-per-role 25
step shapley_dev_extra  $PY scripts/shapley_all.py --split dev --tag _large-v3 --extra
echo "[$(date +%H:%M)] FIN" >> $L/overnight.log
