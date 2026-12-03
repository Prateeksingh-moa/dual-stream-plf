#!/bin/bash
# Prepare LibriSpeech features (HF parquet + MFA alignments) and train the PLF model.
set -e
cd "$(dirname "$0")/.."
RAW=data/raw; FEATS=data/feats
until grep -q HF_DONE $RAW/dl_hf.log; do sleep 30; done
PY=.venv/bin/python
[ -f $FEATS/dev_clean.npz ] || $PY scripts/prep_librispeech.py --audio_glob "$RAW/hf_librispeech/clean/validation/*.parquet" \
  --align_parquet "$(ls $RAW/hf_align/data/dev.clean*)" --out $FEATS/dev_clean
[ -f $FEATS/train_clean_100.npz ] || $PY scripts/prep_librispeech.py --audio_glob "$RAW/hf_librispeech/clean/train.100/*.parquet" \
  --align_parquet "$(ls $RAW/hf_align/data/train.clean.100*)" --out $FEATS/train_clean_100
$PY scripts/train_plf.py --train $FEATS/train_clean_100.npz --dev $FEATS/dev_clean.npz --out runs/plf_full "$@"
echo PIPELINE_DONE
