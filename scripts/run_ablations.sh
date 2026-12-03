#!/bin/bash
# Paper Table III ablations: retrain PLF model without path 2 / without path 3,
# then extract TORGO features with each.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python; F=data/feats
for ab in no_learnable no_direct; do
  [ -f runs/plf_$ab/best.pt ] || $PY scripts/train_plf.py --train $F/train_clean_100.npz --dev $F/dev_clean.npz --out runs/plf_$ab --$ab
  [ -f data/torgo_plf_$ab/plf.npz ] || $PY scripts/extract_torgo.py --torgo data/torgo --ckpt runs/plf_$ab/best.pt --out data/torgo_plf_$ab
done
echo ABLATIONS_DONE
