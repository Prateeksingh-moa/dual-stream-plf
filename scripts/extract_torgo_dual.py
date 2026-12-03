"""Dual-stream feature extraction on TORGO (proposal Fig. 1).

Uses exactly the same utterance list / microphone choice as the baseline
(<baseline_dir>/utts.csv), so results are directly comparable.
Per utterance, on a common 10 ms grid (t_k = 0.005 + 0.01 k):
  V : (T, 21) PLF logits from frozen wav2vec2 layer 9 + trained PLF head
      (native 20 ms, linearly interpolated onto the grid)
  P : (T, 4) prosody (F0 st, dF0, relative energy dB, periodicity)
Writes <out>/dual.npz with keys '<key>|V' and '<key>|P'.
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.features import load_audio  # noqa: E402
from plf.prosody import prosody  # noqa: E402
from plf.w2v import FrozenW2V, w2v_frame_times  # noqa: E402
from plf.w2v_plf import W2VPLFHead  # noqa: E402

ROOT = None


def wav_path(key, mic):
    spk, sess, uid = key.split("/")
    return os.path.join(ROOT, spk, sess, f"wav_{mic}Mic", uid + ".wav")


def _pros(args):
    key, mic = args
    x = load_audio(wav_path(key, mic))
    T = int(len(x) / 16000 / 0.01)
    grid = 0.005 + 0.01 * np.arange(T)
    return key, prosody(x, grid)


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--torgo", required=True)
    ap.add_argument("--baseline_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ROOT = a.torgo
    os.makedirs(a.out, exist_ok=True)
    utts = pd.read_csv(os.path.join(a.baseline_dir, "utts.csv"), keep_default_na=False)

    with Pool(8) as pool:
        P = dict(pool.imap(_pros, zip(utts.key, utts.mic), chunksize=16))
    print("prosody done", len(P), flush=True)

    ck = torch.load(a.ckpt)
    head = W2VPLFHead().cuda().eval(); head.load_state_dict(ck["model"])
    enc = FrozenW2V(ck["layer"])
    out = {}
    for i, (key, mic) in enumerate(zip(utts.key, utts.mic)):
        x = load_audio(wav_path(key, mic))
        with torch.no_grad():
            v = head(torch.from_numpy(enc(x)).cuda().float())["plf"].cpu().numpy()
        pr = P[key]
        grid = 0.005 + 0.01 * np.arange(len(pr))
        tw = w2v_frame_times(len(v))
        V = np.stack([np.interp(grid, tw, v[:, f]) for f in range(v.shape[1])], 1)
        out[key.replace("/", "|") + "|V"] = V.astype(np.float16)
        out[key.replace("/", "|") + "|P"] = pr.astype(np.float16)
        if i % 1000 == 0:
            print(i, flush=True)
    np.savez(os.path.join(a.out, "dual.npz"), **out)
    utts.to_csv(os.path.join(a.out, "utts.csv"), index=False)
    os.system(f"cp {os.path.join(a.baseline_dir, 'fda.csv')} {a.out}/")
    print("done", len(utts))


if __name__ == "__main__":
    main()
