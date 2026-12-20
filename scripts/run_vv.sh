#!/usr/bin/env bash
# Run ELISHA's external-oracle AMOS V&V suite (`elisha_vv_amos_mpi`) and regenerate the V&V Markdown tables and
# light/dark documentation figures when `docs/scripts/make_vv_tables.py` and `make_vv_figures.py` are present.
#
# Usage: bash scripts/run_vv.sh [--np N] [--data-dir DIR] [--python PYTHON]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

NP=2
DATA_DIR="exe/vv-data"
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --np | -n )     NP="$2"; shift 2 ;;
    --data-dir )    DATA_DIR="$2"; shift 2 ;;
    --python )      PYTHON_BIN="$2"; shift 2 ;;
    * )             printf "Unknown argument: %s\n" "$1" >&2; exit 2 ;;
  esac
done

if [[ ! -x exe/elisha_vv_amos_mpi ]]; then
  fobis build --mode tests-gnu -t elisha_vv_amos_mpi.F90
fi

mkdir -p "$DATA_DIR"
ELISHA_VV_DIR="$DATA_DIR" mpirun -np "$NP" ./exe/elisha_vv_amos_mpi

if [[ -f docs/scripts/make_vv_tables.py ]]; then
  "$PYTHON_BIN" docs/scripts/make_vv_tables.py --data "$DATA_DIR"
fi
if [[ -f docs/scripts/make_vv_figures.py ]]; then
  "$PYTHON_BIN" docs/scripts/make_vv_figures.py --data "$DATA_DIR"
fi
