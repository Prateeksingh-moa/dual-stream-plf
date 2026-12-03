#!/bin/bash
# Segmental-stream PLF head training -> TORGO dual-stream extraction.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python; W=data/w2v9
until grep -q W2V_PREP_DONE logs/w2v_prep.log; do sleep 30; done
[ -f runs/w2v_plf/best.pt ] || $PY scripts/train_w2v_plf.py --train_dir $W/train --dev_dir $W/dev --out runs/w2v_plf
[ -f data/torgo_dual/dual.npz ] || $PY scripts/extract_torgo_dual.py --torgo data/torgo \
   --baseline_dir data/torgo_plf --ckpt runs/w2v_plf/best.pt --out data/torgo_dual
echo DUAL_PIPELINE_DONE
