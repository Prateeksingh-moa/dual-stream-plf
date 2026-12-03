# Dual-Stream Prosodic–Phonological Feature Fusion for Pathological Speech Analysis

Interpretable phonological features (PLFs) from a frozen self-supervised speech model (XLS-R),
fused with Praat prosody through a learned gate, for **pathology classification** and
**intelligibility (DIA) prediction** on the Dutch COPAS corpus.

The baseline is Thienpondt et al., *"Weakly Supervised Phonological Features for Pathological
Speech Analysis"*, ICASSP 2025, which we re-implement and evaluate under the same protocol.

![Architecture](figures/arch_dual_stream.png)

## Method

**Phonological stream.** XLS-R-300M (frozen, layer 17) → PLF head (LayerNorm → FC 256 → GELU → FC 21)
→ 21 phonological feature posteriors per 20 ms (voiced, nasal, vowel, front, plosive, labial, …),
interpolated to 10 ms. The head is trained on healthy Dutch speech (MLS Dutch, 100 h) with phone
labels only, using the baseline's three training paths:

| Path | Phone prediction from | Purpose |
|---|---|---|
| 1 | 21 PLFs × fixed phone–feature matrix *M* | forces each output to mean its feature |
| 2 | 21 PLFs × *M*·*S* (learnable *S* > 0) + scale/offset | adapts feature importance to real speech |
| 3 | 256-d hidden layer → linear | direct phone signal, stable training |

**Prosodic stream.** Praat (Parselmouth), 10 ms: F0 in semitones, ΔF0, energy relative to the
utterance maximum, periodicity (HNR).

**Gated fusion and back end.**
`g = σ(W_g [v ‖ p])`, `z = g ⊙ W_v v + (1 − g) ⊙ W_p p` (64-d) → Conv1D (k = 5, residual)
→ BiGRU (64 + 64) → attentive statistics pooling (256) → FC 128 → heads:
6-way pathology (CE), DIA (sigmoid, MSE), projection (64, InfoNCE, training only).
Loss = CE + 1·MSE + 0.1·InfoNCE. Speaker prediction = mean over the speaker's sentences.

## Results on COPAS (122 speakers, 5 × 5-fold speaker CV, identical splits)

| System | 6-way ACC | macro-F1 | DIA RMSE | Pearson r |
|---|---|---|---|---|
| Majority class / mean DIA | .393 | .094 | 12.96 | – |
| Baseline method: log-mel PLFs → PER | .411 | .309 | 11.24 | .51 |
| Baseline method: log-mel PLFs → histogram | .670 | .501 | 10.13 | .62 |
| XLS-R PLFs → histogram | .702 | .539 | **9.24** | **.70** |
| **Dual-stream, gate (proposed)** | **.802** | **.628** | 9.91 | .66 |

Ablations (6-way ACC): PLF only .785 · prosody only .652 · no InfoNCE .795 · log-mel front end .762.
Recording-confound check: models trained on non-speech frames only reach .33–.43 (chance level),
so the results reflect the speech rather than the microphone. All numbers are in `results/`.

## Repository layout

```
plf/                  model code
  phonology.py          21 PLFs, phone sets, phone–feature matrix M (PLF_LANG=en|nl)
  phonology_nl.py       Dutch phone set and feature definitions
  model.py              baseline log-mel CNN PLF model and the PLF→phone paths
  w2v.py, w2v_plf.py    XLS-R / wav2vec 2.0 features and the PLF head
  prosody.py            Praat prosody stream
  dual.py               dual-stream model (gate / concat / single-stream) and InfoNCE
  features.py, decode.py, flooring.py
scripts/
  fetch_nl_data.sh      download MLS Dutch and pretrained models
  run_nl_pipeline.sh    Dutch PLF training: G2P → CTC alignment → layer probe → PLF heads
  run_copas.sh          COPAS feature extraction, baseline protocol, dual-stream model
  run_copas_ablations.sh  ablations and confound checks
  make_arch_figure.py   architecture figure
  *_torgo*, run_dual_*.sh English pilot on TORGO (LibriSpeech-trained PLFs)
results/              metrics (JSON) for every experiment
weights/              trained Dutch PLF models (MLS Dutch)
figures/              architecture figure (PDF / SVG / PNG)
```

## Pretrained weights (`weights/`)

PLF models trained on MLS Dutch (public data; no COPAS data involved). Load with `PLF_LANG=nl`.

| File | Model | Notes |
|---|---|---|
| `xlsr_plf_head_nl.pt` | XLS-R PLF head (final) | on XLS-R-300M layer 17; Dutch dev phone error 0.12 |
| `xlsr_plf_head_nl_it0.pt` | XLS-R PLF head, iteration 0 | trained on the CTC bootstrap alignment (ablation) |
| `logmel_plf_cnn_nl.pt` | baseline log-mel CNN PLF model | re-implementation of Thienpondt et al.; dev phone error 0.49 |

```python
import torch                                   # run with PLF_LANG=nl
from plf.w2v_plf import W2VPLFHead
ck = torch.load("weights/xlsr_plf_head_nl.pt", map_location="cpu", weights_only=False)
head = W2VPLFHead(d_in=ck["d_in"]); head.load_state_dict(ck["model"]); head.eval()
# input: XLS-R-300M hidden states of layer ck["layer"] (17), shape (T, 1024) -> head(h)["plf"]: (T, 21)
```

The XLS-R backbone itself is the public `facebook/wav2vec2-xls-r-300m`. The dual-stream model is trained
per cross-validation fold on COPAS and is not distributed.

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# espeak-ng for Dutch G2P is bundled via espeakng-loader
mkdir data            # or symlink to a large disk: ln -s /path/to/storage data
bash scripts/fetch_nl_data.sh
bash scripts/run_nl_pipeline.sh       # trains the Dutch PLF models into runs/
bash scripts/run_copas.sh             # needs COPAS in data/copas_raw (see below)
```

**COPAS** is distributed under licence by the Dutch Language Institute (IVDNT) and is not included.
After obtaining it, place it under `data/copas_raw/`. No COPAS audio, features or per-speaker
predictions are part of this repository.

## Citation of the baseline

```
J. Thienpondt et al., "Weakly Supervised Phonological Features for Pathological Speech Analysis,"
ICASSP 2025.
```
