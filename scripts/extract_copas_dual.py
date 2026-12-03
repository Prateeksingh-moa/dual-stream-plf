"""Dual-stream inputs for COPAS, built on an extract_copas.py --kind w2v output dir
(same sentences, same PLF head): per sentence on a 10 ms grid (t_k = 0.005 + 0.01 k)
  V : (T, 21) PLF logits of the w2v head (native 20 ms, linearly interpolated)
  P : (T, 4)  prosody (F0 st, dF0, relative energy dB, periodicity), plf/prosody.py
Writes <out>/dual.npz ('<key>|V', '<key>|P') and <out>/utts.csv.
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.features import frame_times, load_audio  # noqa: E402
from plf.prosody import prosody  # noqa: E402
from plf.w2v import w2v_frame_times  # noqa: E402

COPAS = "data/copas_raw/Data/Data"


def _spk(args):
    spk, rows = args
    x = load_audio(os.path.join(COPAS, "TM", f"{spk}_TM.wav"))
    out = {}
    for key, t0, t1 in rows:
        seg = x[int(t0 * 16000): int(t1 * 16000)]
        T = int(len(seg) / 16000 / 0.01)
        out[key] = prosody(seg, 0.005 + 0.01 * np.arange(T))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w2v_dir", required=True, help="extract_copas.py output dir (--kind w2v or mel)")
    ap.add_argument("--kind", default="w2v", choices=["w2v", "mel"], help="native PLF frame rate: 20 ms (w2v) / 10 ms (mel)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    utts = pd.read_csv(os.path.join(a.w2v_dir, "utts.csv"), keep_default_na=False, dtype={"speaker": str})
    plf = np.load(os.path.join(a.w2v_dir, "plf.npz"))
    jobs = [(s, list(zip(g.key, g.t0, g.t1))) for s, g in utts.groupby("speaker", sort=False)]
    P = {}
    with Pool(6) as pool:
        for d in pool.imap(_spk, jobs):
            P.update(d)
    ft = w2v_frame_times if a.kind == "w2v" else frame_times
    out = {}
    for key in utts.key:
        kk = key.replace("/", "|")
        v = plf[kk].astype(np.float32); pr = P[key]
        grid = 0.005 + 0.01 * np.arange(len(pr))
        V = np.stack([np.interp(grid, ft(len(v)), v[:, f]) for f in range(v.shape[1])], 1)
        out[kk + "|V"] = V.astype(np.float16); out[kk + "|P"] = pr.astype(np.float16)
    np.savez(os.path.join(a.out, "dual.npz"), **out)
    utts.to_csv(os.path.join(a.out, "utts.csv"), index=False)
    print("done", len(utts))


if __name__ == "__main__":
    main()
