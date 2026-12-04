# Utilidades comunes de las cadenas (se hace `source`). Configuración compartida dev/test en un solo sitio.
PY=.venv/bin/python
L=results/logs
IG_STEPS=64
IG_CAP="hallucinated=4,twin=4,real_clean=1"
mkdir -p "$L"
# step <log> <nombre> <cmd...>: ejecuta, guarda log propio y marca OK/FALLÓ en el log de la cadena
step() { local chain=$1 name=$2; shift 2; echo "[$(date +%H:%M)] $name" >> "$L/$chain.log"
  if "$@" > "$L/$name.log" 2>&1; then echo "[$(date +%H:%M)] $name OK" >> "$L/$chain.log"
  else echo "[$(date +%H:%M)] $name FALLÓ" >> "$L/$chain.log"; fi; }
lock_gpu() { exec 9>"$L/overnight.lock"; flock 9; }
