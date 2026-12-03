#!/bin/bash
# Dutch PLF models for COPAS: MLS Dutch subset -> bootstrap CTC alignment -> XLS-R layer probe
# -> PLF head (iteration 0) -> Viterbi re-alignment with our head -> final XLS-R PLF head and
# the paper's log-mel PLF model on the refined alignments -> decoder penalty tuning.
set -e
cd "$(dirname "$0")/.."
export PLF_LANG=nl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
PY=${PY:-.venv/bin/python}; NL=data/nl
mkdir -p $NL logs
[ -f $NL/dev.parquet ] || $PY scripts/prep_mls_nl.py --out $NL
for s in dev train; do
  [ -f $NL/align0_$s.parquet ] || $PY scripts/align_nl.py --mode ctc --manifest $NL/$s.parquet --out $NL/align0_$s.parquet
done
[ -f logs/nl_probe.log ] || $PY scripts/prep_feats_nl.py --kind probe --manifest $NL/dev.parquet --align $NL/align0_dev.parquet --out - > logs/nl_probe.log
L=$(sort -k6 -n logs/nl_probe.log | tail -1 | awk '{print $2}'); echo "XLS-R layer $L"
for s in dev train; do
  $PY scripts/prep_feats_nl.py --kind w2v --layer $L --manifest $NL/$s.parquet --align $NL/align0_$s.parquet --out $NL/xlsr$L/$s
done
H="--layer $L --w2v data/models/wav2vec2-xls-r-300m"
[ -f runs/nl_w2v_it0/best.pt ] || $PY scripts/train_w2v_plf.py --train_dir $NL/xlsr$L/train --dev_dir $NL/xlsr$L/dev --out runs/nl_w2v_it0 $H
for s in dev train; do
  [ -f $NL/align1_$s.parquet ] || $PY scripts/align_nl.py --mode refine --ckpt runs/nl_w2v_it0/best.pt --shards $NL/xlsr$L/$s \
    --manifest $NL/$s.parquet --out $NL/align1_$s.parquet
  $PY scripts/prep_feats_nl.py --kind relabel --manifest $NL/$s.parquet --align $NL/align1_$s.parquet --out $NL/xlsr$L/$s
done
[ -f runs/nl_w2v/best.pt ] || $PY scripts/train_w2v_plf.py --train_dir $NL/xlsr$L/train --dev_dir $NL/xlsr$L/dev --out runs/nl_w2v $H
for s in dev train; do
  [ -f $NL/mel_$s.npz ] || $PY scripts/prep_feats_nl.py --kind mel --manifest $NL/$s.parquet --align $NL/align1_$s.parquet --out $NL/mel_$s.npz
done
[ -f runs/nl_plf_full/best.pt ] || $PY scripts/train_plf.py --train $NL/mel_train.npz --dev $NL/mel_dev.npz --out runs/nl_plf_full
$PY scripts/tune_decoder.py runs/nl_plf_full/best.pt $NL/mel_dev.npz > logs/nl_tune_mel.log
$PY scripts/tune_decoder_w2v.py runs/nl_w2v/best.pt $NL/xlsr$L/dev/0000.npz > logs/nl_tune_w2v.log
echo NL_PIPELINE_DONE
