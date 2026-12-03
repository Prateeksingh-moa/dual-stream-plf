#!/bin/bash
# Evaluate the Table III ablation feature sets (chunk level).
cd "$(dirname "$0")/.."
for ab in no_learnable no_direct; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/eval_baseline.py \
    --feat_dir data/torgo_plf_$ab --out results/ablation_$ab.json --grans chunk
done
echo EVAL_ABLATIONS_DONE
