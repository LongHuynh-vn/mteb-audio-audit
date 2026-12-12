#!/bin/sh
# Use a fresh copy for regeneration. The recorded result files are replaced.
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=1
export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export MTEB_AUTO_INSTALL_EXTRAS=0
unset PYTHONPATH

run_module() {
    module=$1
    shift
    nice -n 15 uv run --frozen --no-sync python -m "audit.$module" "$@"
}

mode=${1:-all}
case "$mode" in
    verify)
        nice -n 15 uv run --no-project --python 3.15 python -B -m audit.verify --checksums
        exit 0 ;;
    all|core|scope|checks) ;;
    *) echo "Use verify, checks, core, scope or all" >&2; exit 2 ;;
esac
sh scripts/setup.sh
run_module legacy
if [ "$mode" = all ] || [ "$mode" = core ]; then
    run_module fetch
    run_module protocol
    run_module carry
    run_module loader
    run_module encode
    run_module score
    run_module convergence
    run_module convergence --matched
    run_module purge
    run_module replay base
    (export PYTHONPATH="$PWD/.local/patched"; run_module replay patched)
    run_module replay compare
    run_module wave
    run_module purge --linked --task urbansound8K
    run_module wave_provenance
    run_module wave_sensitivity
    run_module wave_protocols
    run_module matched_run --workers 3 --resume
    run_module matched_wave
    run_module verify
    run_module matched_verify
    run_module matched_wave --check
fi
if [ "$mode" = all ] || [ "$mode" = scope ]; then
    run_module scope
    run_module scope_gtzan
    run_module scope_repeats
    for model in yamnet vggish; do
        run_module music extract "$model"
        run_module music analyze "$model"
    done
fi
if [ "$mode" = checks ]; then
    run_module verify
    run_module wave_protocols --check
    run_module replay base --ids
    (export PYTHONPATH="$PWD/.local/patched"; run_module replay patched --ids)
    run_module matched_verify
    run_module matched_wave --check
    run_module replay compare
fi
if [ "$mode" = checks ] || [ "$mode" = all ]; then
    run_module check_extensions
fi
nice -n 15 uv run --frozen --no-sync python -m pytest -q tests
