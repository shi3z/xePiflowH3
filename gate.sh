#!/bin/bash
# single-run quality gate: gate.sh NAME 'json cfg'  (server must run with SPARSE_ATTN=1; REF = dense same-seed video)
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=${XEPI_ROOT:-/data/xepiflow}; PY=$ROOT/.venv/bin/python; REF=${REF:-$ROOT/ComfyUI/output/pih3/cap_00001_.mp4}
echo "$2" > $ROOT/sparse.cfg; sleep 1
N=$1_$RANDOM; W=$(SALT=$RANDOM $PY $HERE/run_pih3.py $N 864 480 124 2 | tail -1 | grep -o '"wall": [0-9.]*')
echo "$1 $W | $($PY -I $HERE/qual.py $REF $ROOT/ComfyUI/output/pih3/${N}_00001_.mp4)"
