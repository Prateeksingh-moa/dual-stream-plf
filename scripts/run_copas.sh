#!/bin/bash
# COPAS evaluation chain: final Dutch models -> PLF features -> paper protocol (eval_copas.py)
# and our dual-stream model (train_dual_copas.py; gate = proposed, plf / pros = single-stream ablations).
cd "$(dirname "$0")/.."
export PLF_LANG=nl; PY=.venv/bin/python; S=data/copas_feats
OMP_NUM_THREADS=2 $PY scripts/extract_copas.py --kind w2v --ckpt runs/nl_w2v/best.pt --penalty 2 --out $S/w2v > logs/copas_ext_w2v.log 2>&1 || exit 1
OMP_NUM_THREADS=2 $PY scripts/extract_copas_dual.py --w2v_dir $S/w2v --out $S/dual > logs/copas_ext_dual.log 2>&1 || exit 1
chmod -R go-rwx $S
OMP_NUM_THREADS=1 $PY scripts/eval_copas.py --feat_dir $S/w2v --out results/copas_w2v.json > logs/copas_eval_w2v.log 2>&1 &
for fu in gate plf pros; do
  OMP_NUM_THREADS=2 $PY scripts/train_dual_copas.py --feat_dir $S/dual --fusion $fu --out results/copas_dual_$fu.json > logs/copas_dual_$fu.log 2>&1
done
while [ ! -s $S/mel/utts.csv ]; do sleep 60; done
OMP_NUM_THREADS=1 $PY scripts/eval_copas.py --feat_dir $S/mel --out results/copas_mel.json > logs/copas_eval_mel.log 2>&1
wait; echo COPAS_ALL_DONE
