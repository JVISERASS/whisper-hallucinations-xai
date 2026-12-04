#!/usr/bin/env bash
# Apertura ÚNICA del split de test. Código, umbrales y reglas congelados.
# Se niega si el árbol git está sucio o si el marcador results/TEST_OPENED.md ya existe.
set -u
cd "$(dirname "$0")/.." || exit 1
source scripts/lib_chain.sh
M=results/TEST_OPENED.md; TH=results/detector/thresholds_large-v3.json
[ -f "$M" ] && { echo "test ya se abrió:"; cat "$M"; exit 1; }
[ -n "$(git status --porcelain --untracked-files=no)" ] && { echo "árbol git sucio: commitea antes de abrir test"; exit 1; }
[ -f "$TH" ] || { echo "faltan los umbrales de dev ($TH)"; exit 1; }
{ echo "# Apertura de test"; echo; echo "- commit congelado: \`$(git rev-parse HEAD)\`"
  echo "- fecha: $(date -Iseconds)"; echo "- sha256 umbrales: \`$(sha256sum "$TH" | cut -d' ' -f1)\`"
  echo "- umbrales: \`$(tr -d '\n ' < "$TH")\`"; } > "$M"
echo "marcador escrito en $M"
export OPEN_TEST=1
lock_gpu
step test label_test_large  $PY scripts/build_dataset.py label --split test --model openai/whisper-large-v3 --tag _large-v3
step test label_test_small  $PY scripts/build_dataset.py label --split test --model openai/whisper-small
step test shapley_test      $PY scripts/shapley_all.py --split test --tag _large-v3
step test detector_test     $PY scripts/detector.py eval --split test --tag _large-v3
step test explanations_test $PY scripts/run_explanations.py --split test --tag _large-v3 --ig-steps $IG_STEPS --ig-per-role "$IG_CAP"
step test final_stats_test  $PY scripts/final_stats.py --split test
step test vad_test          $PY scripts/vad_baseline.py --split test
step test figures_test      $PY scripts/make_figures.py --split test
step test numbers_test      $PY scripts/report_numbers.py --confirm test
echo "[$(date +%H:%M)] FIN test" >> $L/test.log
