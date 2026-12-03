"""Tune the Viterbi phone-switch penalty on LibriSpeech dev-clean (PER vs. MFA labels)."""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.model import PLFModel
from plf.decode import viterbi, to_phones
from plf.phonology import PHONES
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_baseline import edit_ops

ck = torch.load(sys.argv[1]); m = PLFModel(); m.load_state_dict(ck["model"]); m.eval()
d = np.load(sys.argv[2]); off = d["offsets"]
rng = np.random.RandomState(0); idx = rng.choice(len(off) - 1, 300, replace=False)
items = []
with torch.no_grad():
    for i in idx:
        s, e = off[i], off[i + 1]
        o = m(torch.tensor(d["mel"][s:e].astype(np.float32))[None])
        lp = torch.log_softmax(o["p1"][0], -1).numpy()
        lab = d["lab"][s:e]; lab = lab[lab >= 0]
        items.append((lp, to_phones(lab)))
for pen in [0, 2, 4, 6, 8, 10, 12, 15, 20]:
    S = D = I = N = 0
    for lp, ref in items:
        a, b, c = edit_ops(ref, to_phones(viterbi(lp, pen)))
        S += a; D += b; I += c; N += len(ref)
    print(f"penalty {pen:3d}: PER {(S+D+I)/N:.3f} (sub {S/N:.3f} del {D/N:.3f} ins {I/N:.3f})", flush=True)
