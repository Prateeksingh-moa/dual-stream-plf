#!/bin/bash
# Remaining COPAS experiments, one lane per GPU (e.g. CUDA_VISIBLE_DEVICES=0 bash scripts/run_copas_ablations.sh lane1).
#   lane1: dual gate (rerun, saves predictions) | gate->concat | gate on iteration-0 XLS-R head
#   lane2: plf-only, pros-only (rerun, saves predictions) | gate on non-speech frames (confound check)
#   lane3: gate without InfoNCE | dual gate with the paper's log-mel PLF front end | paper-protocol
#          evals with saved predictions (+ non-speech-frame histogram checks)
cd "$(dirname "$0")/.."
export PLF_LANG=nl OMP_NUM_THREADS=3; PY=.venv/bin/python; S=data/copas_feats
D="$PY scripts/train_dual_copas.py"
case $1 in
lane1)
  $D --feat_dir $S/dual --fusion gate --out results/copas_dual_gate.json > logs/copas_dual_gate.log 2>&1
  $D --feat_dir $S/dual --fusion concat --out results/copas_dual_concat.json > logs/copas_dual_concat.log 2>&1
  $PY scripts/fix_it0_times.py && $PY scripts/extract_copas_dual.py --w2v_dir $S/w2v_it0 --out $S/dual_it0 > logs/copas_ext_dual_it0.log 2>&1
  $D --feat_dir $S/dual_it0 --fusion gate --out results/copas_dual_gate_it0.json > logs/copas_dual_gate_it0.log 2>&1 ;;
lane2)
  for fu in plf pros; do $D --feat_dir $S/dual --fusion $fu --out results/copas_dual_$fu.json > logs/copas_dual_$fu.log 2>&1; done
  $D --feat_dir $S/dual --fusion gate --frames nonspeech --out results/copas_dual_gate_nonspeech.json > logs/copas_dual_gate_nonspeech.log 2>&1 ;;
lane3)
  $D --feat_dir $S/dual --fusion gate --lam_nce 0 --out results/copas_dual_gate_nonce.json > logs/copas_dual_gate_nonce.log 2>&1
  $PY scripts/extract_copas_dual.py --kind mel --w2v_dir $S/mel --out $S/dual_mel > logs/copas_ext_dual_mel.log 2>&1
  $D --feat_dir $S/dual_mel --fusion gate --out results/copas_dual_gate_mel.json > logs/copas_dual_gate_mel.log 2>&1
  for k in mel w2v w2v_it0; do OMP_NUM_THREADS=1 $PY scripts/eval_copas.py --feat_dir $S/$k --out results/copas_$k.json > logs/copas_eval_$k.log 2>&1; done
  for k in mel w2v; do OMP_NUM_THREADS=1 $PY scripts/eval_copas.py --feat_dir $S/$k --frames nonspeech --out results/copas_${k}_nonspeech.json > logs/copas_eval_${k}_nonspeech.log 2>&1; done ;;
esac
chmod -R go-rwx $S
echo "$1 DONE" >> logs/copas_ablations.done
