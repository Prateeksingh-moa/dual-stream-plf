#!/bin/bash
# Separate PLF extractor (log-mel CNN vs wav2vec2) from classifier (paper histogram/PER
# grid vs temporal model), each on all / speech-only / non-speech-only frames.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 S=data
one() { name=$1; shift
  [ -f results/dual_$name.json ] || .venv/bin/python scripts/train_dual.py --out results/dual_$name.json --fusion plf "$@" > logs/dual_$name.log 2>&1
  echo "$name: $(grep SEED-AVG logs/dual_$name.log)"; }
export -f one
# GPU: temporal model, PLF-only
printf '%s\n' "mel_plf --feat_dir $S/torgo_dual_mel" "plf_speech --feat_dir $S/torgo_dual --frames speech" \
  "mel_plf_speech --feat_dir $S/torgo_dual_mel --frames speech" "plf_nonspeech --feat_dir $S/torgo_dual --frames nonspeech" \
  "mel_plf_nonspeech --feat_dir $S/torgo_dual_mel --frames nonspeech" \
  | xargs -P 3 -I{} bash -c 'one {}' &
# CPU: paper classifier grid, chunk level
ev() { out=$1; shift; [ -f results/$out.json ] || .venv/bin/python scripts/eval_baseline.py --grans chunk --out results/$out.json "$@" > logs/$out.log 2>&1
  echo "$out: $(grep '^\[chunk\] PLF' logs/$out.log | cut -c1-200)"; }
ev hist_w2v --feat_dir $S/torgo_w2v_hist --feats "PLF histogram"
ev hist_w2v_speech --feat_dir $S/torgo_w2v_hist --feats "PLF histogram" --frames speech
ev hist_mel_speech --feat_dir $S/torgo_plf --feats "PLF histogram" --frames speech
ev hist_w2v_nonspeech --feat_dir $S/torgo_w2v_hist --feats "PLF histogram" --frames nonspeech
ev hist_mel_nonspeech --feat_dir $S/torgo_plf --feats "PLF histogram" --frames nonspeech
wait
echo DISENTANGLE_DONE
