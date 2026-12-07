#!/bin/bash
# usage: exp.sh NAME 'json-cfg'  (server running with SPARSE_ATTN=1; REF = dense reference video of the same seed)
# 2 runs (the 1st warms JIT for new shapes), seed 2, unique salt/filename; prints wall time + PSNR vs REF.
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=${XEPI_ROOT:-/data/xepiflow}; PY=$ROOT/.venv/bin/python
REF=${REF:?set REF=/path/to/dense_seed2.mp4}
echo "$2" > $ROOT/sparse.cfg; sleep 1
for i in 1 2; do
  N=$1_${i}_$RANDOM
  W=$(SALT=$RANDOM $PY $HERE/run_pih3.py $N 864 480 124 2 | tail -1 | grep -o '"wall": [0-9.]*')
done
echo "$1 $W | $($PY -I $HERE/qual.py $REF $ROOT/ComfyUI/output/pih3/${N}_00001_.mp4)"
