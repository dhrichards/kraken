#!/usr/bin/env bash
# From the Kraken source tree run "bash scripts/run_rift200.sh OUTPUT_ROOT [CASE ...]".
# Output includes an axes directory and one subdirectory per case.
set -eu
cd "$(dirname "$0")/.."
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 OUTPUT_ROOT [fast onsetWide z10 halfDt oldK pin s100 s100wide h40 tests200 thickOnly reference]" >&2
    exit 2
fi
mkdir -p "$1"
out=$(cd "$1" && pwd)
shift
if [[ $# == 0 ]]; then set -- fast onsetWide; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
py=${PYTHON:-python3}
"$py" setup.py build_ext --inplace
"$py" scripts/make_rift_grids.py --out "$out/axes"
for name in "$@"; do
    more=()
    extra=()
    mesh=strip
    common=(--wet --updated --second)
    ramp=(--ramp-days .4 --steps 10 --ramp-mm 5 --hold-days .08 --hold-steps 2)
    supports=(--free-float)
    strength=546.04
    case "$name" in
        fast) extra=(--max-its 600 --safe-after 400 --checkpoint-every 9) ;;
        onsetWide) mesh=stripWide; extra=(--max-its 220 --safe-after 150 --checkpoint-every 10) ;;
        halfDt) ramp=(--ramp-days .4 --steps 20 --ramp-mm 5 --hold-days .08 --hold-steps 4)
                extra=(--max-its 500 --safe-after 400) ;;
        z10) mesh=stripZ; extra=(--max-its 550 --safe-after 400) ;;
        oldK|pin) ramp=(--equilibrium-only); extra=(--safe-after 240 --max-its 320)
                  if [[ $name == oldK ]]; then strength=250; else supports=(); fi ;;
        s100|s100wide) mesh=path10
                       if [[ $name == s100wide ]]; then mesh=path10wide; fi
                       ramp=(--ramp-days 10 --ramp-mm 10 --steps 10 --hold-days 2 --hold-steps 4)
                       extra=(--max-its 400) ;;
        tests200) ramp=(--steps 2 --ramp-days .08 --ramp-mm 1 --hold-days 0 --hold-steps 0)
                  extra=(--safe-after 150 --max-its 220 --cell-fields --checkpoint-every 1) ;;
        h40) mesh=""; ramp=() ;;
        thickOnly) mesh=""; ramp=()
                   extra=(--box 240 120 200 --cells 24 9 10 --seed 60 --grade-y --max-its 400) ;;
        reference) mesh=path10; strength=250; supports=(); ramp=(); extra=(--max-its 180) ;;
        *) echo "Unknown case $name" >&2; exit 2 ;;
    esac
    if [[ -n "$mesh" ]]; then
        more=(--axes-file "$out/axes/$mesh.json" --seed 300 --Kic "$strength" "${supports[@]}")
    fi
    mpirun -n "${NP:-3}" "$py" scripts/viscorift3d.py "${common[@]}" "${more[@]}" \
        "${ramp[@]}" "${extra[@]}" --out "$out/$name"
done
