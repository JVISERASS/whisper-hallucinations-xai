#!/usr/bin/env bash
# Segunda cadena: espera a que termine overnight.sh (mismo cerrojo) y genera traza de IG + figuras de dev.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; L=results/logs
exec 9>results/logs/overnight.lock; flock 9
step() { local name=$1; shift; echo "[$(date +%H:%M)] $name" >> $L/overnight.log
  "$@" > $L/$name.log 2>&1 && echo "[$(date +%H:%M)] $name OK" >> $L/overnight.log || echo "[$(date +%H:%M)] $name FALLÓ" >> $L/overnight.log; }
step final_stats_dev $PY scripts/final_stats.py --split dev
step ig_path_trace   $PY scripts/ig_path_trace.py
step figures_dev     $PY scripts/make_figures.py --split dev
echo "[$(date +%H:%M)] FIN after_overnight" >> $L/overnight.log
