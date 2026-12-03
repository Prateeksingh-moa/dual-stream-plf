#!/bin/bash
# Remaining dual-stream LOSO experiments, run 3 at a time (one job under-uses the GPU).
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 F=data/torgo_dual
one() { name=$1; shift
  [ -f results/dual_$name.json ] || .venv/bin/python scripts/train_dual.py --feat_dir $F --out results/dual_$name.json "$@" > logs/dual_$name.log 2>&1
  echo "$name: $(grep SEED-AVG logs/dual_$name.log)"; }
export -f one
printf '%s\n' "plf --fusion plf" "pros --fusion pros" "concat --fusion concat" "gate_nonce --fusion gate --lam_nce 0" \
  "gate_noM02 --fusion gate --drop_fda M02" "gate_speech --fusion gate --frames speech" "gate_nonspeech --fusion gate --frames nonspeech" \
  | xargs -P 2 -I{} bash -c 'one {}'
echo DUAL_EXPERIMENTS_DONE
