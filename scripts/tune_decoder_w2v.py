"""Tune the Viterbi phone-switch penalty for the wav2vec2 PLF head (paths p1 and p3)
on 300 LibriSpeech dev-clean utterances (PER vs. MFA labels). No TORGO data used.
Optional argv: checkpoint, dev shard (Dutch: PLF_LANG=nl, XLS-R shard, our alignments)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_baseline import edit_ops  # noqa: E402
from plf.decode import to_phones, viterbi  # noqa: E402
from plf.w2v_plf import W2VPLFHead  # noqa: E402

ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else "runs/w2v_plf/best.pt")
m = W2VPLFHead(d_in=ck.get("d_in", 768)); m.load_state_dict(ck["model"]); m.eval()
d = np.load(sys.argv[2] if len(sys.argv) > 2 else "data/w2v9/dev/0000.npz"); off = d["offsets"]
idx = np.random.RandomState(0).choice(len(off) - 1, 300, replace=False)
items = {"p1": [], "p3": []}
with torch.no_grad():
    for i in idx:
        s, e = off[i], off[i + 1]
        o = m(torch.tensor(d["feat"][s:e].astype(np.float32)))
        lab = d["lab"][s:e]; ref = to_phones(lab[lab >= 0])
        for k in items:
            items[k].append((torch.log_softmax(o[k], -1).numpy(), ref))
for k, its in items.items():
    for pen in [0, 1, 2, 3, 4, 6, 8, 10]:
        S = D = I = N = 0
        for lp, ref in its:
            a, b, c = edit_ops(ref, to_phones(viterbi(lp, pen)))
            S += a; D += b; I += c; N += len(ref)
        print(f"{k} penalty {pen:3d}: PER {(S + D + I) / N:.3f} (sub {S / N:.3f} del {D / N:.3f} ins {I / N:.3f})", flush=True)
