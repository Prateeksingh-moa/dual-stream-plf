#!/bin/bash
# Re-download everything the Dutch pipeline needs into data/.
set -e
cd "$(dirname "$0")/.."
S=data; mkdir -p $S/mls_dutch $S/models $S/runs
PY=${PY:-.venv/bin/python}
if [ ! -d $S/mls_dutch/mls_dutch_opus/train ]; then
  wget -c -q -O $S/mls_dutch/mls_dutch_opus.tar.gz https://dl.fbaipublicfiles.com/mls/mls_dutch_opus.tar.gz
  tar -xzf $S/mls_dutch/mls_dutch_opus.tar.gz -C $S/mls_dutch && rm $S/mls_dutch/mls_dutch_opus.tar.gz
fi
$PY - <<'P'
from huggingface_hub import snapshot_download
for r in ["facebook/wav2vec2-xls-r-300m", "facebook/wav2vec2-xlsr-53-espeak-cv-ft"]:
    snapshot_download(r, allow_patterns=["*.json", "*.txt", "pytorch_model.bin"],
                      local_dir="data/models/" + r.split("/")[1])
P
echo FETCH_DONE
