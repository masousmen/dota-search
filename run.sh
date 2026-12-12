#!/bin/sh
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    for py in "${PYTHON:-}" python3.12 python3.11 python3.13 python3.10 \
        "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3" python3
    do
        if command -v "$py" >/dev/null; then break; fi
    done
    "$py" -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
fi
export PYTHONHASHSEED=20260605 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec .venv/bin/python -u main.py "$@"
