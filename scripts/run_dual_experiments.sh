#!/bin/bash
# Dual-stream LOSO experiments: full model, ablations, timing/confound controls.
cd "$(dirname "$0")/.."
PY=.venv/bin/python; F=data/torgo_dual
export OMP_NUM_THREADS=2
run() { name=$1; shift
  [ -f results/dual_$name.json ] || $PY scripts/train_dual.py --feat_dir $F --out results/dual_$name.json "$@" > logs/dual_$name.log 2>&1
  echo "$name: $(grep SEED-AVG logs/dual_$name.log)"; }
run gate --fusion gate
run plf --fusion plf
run pros --fusion pros
run concat --fusion concat
run gate_nonce --fusion gate --lam_nce 0
run gate_noM02 --fusion gate --drop_fda M02
run gate_speech --fusion gate --frames speech
run gate_nonspeech --fusion gate --frames nonspeech
echo DUAL_EXPERIMENTS_DONE
