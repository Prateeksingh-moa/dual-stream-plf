"""Sample figures from COPAS for the final deck (run on the node holding data, PLF_LANG=nl):
  figures/copas_spectrograms.png : the first 'Text Marloes' sentence, one speaker per group (N, D, L, H)
  figures/copas_plf.png          : XLS-R PLF posteriors (sigmoid of head logits) for that sentence, healthy vs dysarthric
Speakers are picked deterministically (closest to a target DIA within each group)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import spectrogram  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.features import load_audio  # noqa: E402
from plf.phonology import PLFS  # noqa: E402

FEAT = "data/copas_feats/w2v"
TM = "data/copas_raw/Data/Data/TM"
INK, INK2 = "#0B0B0B", "#52514E"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#C8C7C2",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
u = pd.read_csv(os.path.join(FEAT, "utts.csv"), keep_default_na=False, dtype={"speaker": str})
u0 = u[u.utt == 0]
NAMES = {"N": "Healthy", "D": "Dysarthria", "L": "Laryngectomy", "H": "Hearing disorder"}
TARGET = {"N": 93, "D": 60, "L": 75, "H": 70}
pick = {}
for g, t in TARGET.items():
    c = u0[u0.group == g]
    pick[g] = c.iloc[(c.dia - t).abs().argsort().iloc[0]]
print({g: (r.speaker, r.dia, round(r.dur, 2)) for g, r in pick.items()})
sentence = pick["N"].prompt

# ---- spectrograms
tmax = max(r.dur for r in pick.values())
fig, axes = plt.subplots(2, 2, figsize=(13, 5.6), sharex=True, sharey=True, constrained_layout=True)
for ax, (g, r) in zip(axes.flat, pick.items()):
    x = load_audio(os.path.join(TM, f"{r.speaker}_TM.wav"))[int(r.t0 * 16000): int(r.t1 * 16000)]
    f, t, S = spectrogram(x, 16000, nperseg=400, noverlap=240, nfft=512)
    D = 10 * np.log10(S + 1e-12); D -= D.max()
    im = ax.pcolormesh(t, f / 1000, D, vmin=-80, vmax=0, cmap="Greys", shading="auto", rasterized=True)
    ax.set_title(f"{NAMES[g]} · DIA {int(r.dia)} · {r.dur:.1f} s", loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_xlim(0, tmax); ax.set_ylim(0, 8)
for ax in axes[1]:
    ax.set_xlabel("Time (s)")
for ax in axes[:, 0]:
    ax.set_ylabel("Frequency (kHz)")
cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01); cb.set_label("Level (dB re max)", color=INK2)
fig.savefig("figures/copas_spectrograms.png", dpi=200)

# ---- PLF posteriors
z = np.load(os.path.join(FEAT, "plf.npz"))
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True, constrained_layout=True)
for ax, g in zip(axes, ["N", "D"]):
    r = pick[g]
    V = 1 / (1 + np.exp(-z[r.key.replace("/", "|")].astype(np.float32)))
    t = np.arange(len(V)) * 0.02
    im = ax.pcolormesh(t, np.arange(len(PLFS)), V.T, vmin=0, vmax=1, cmap="Blues", shading="nearest", rasterized=True)
    ax.set_title(f"{NAMES[g]} · DIA {int(r.dia)}", loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_xlabel("Time (s)"); ax.set_xlim(0, tmax)
axes[0].set_yticks(range(len(PLFS))); axes[0].set_yticklabels(PLFS, fontsize=9); axes[0].invert_yaxis()
cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01); cb.set_label("PLF posterior", color=INK2)
fig.savefig("figures/copas_plf.png", dpi=200)
print("sentence:", sentence)
