"""Feature-directory variants that separate the PLF extractor from the classifier.

  torgo_dual_mel : dual-stream format (V|P) with V = the paper's log-mel PLF logits
                   (baseline extractor, frame centres t*10ms + 16ms) interpolated onto
                   the 10 ms dual grid; P copied unchanged. -> temporal model on paper PLFs.
  torgo_w2v_hist : baseline format (plf.npz) with the wav2vec2-head PLF logits.
                   -> paper histogram + classifier grid on wav2vec2 PLFs.
"""
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.features import frame_times  # noqa: E402

S = "data"
mel = np.load(f"{S}/torgo_plf/plf.npz")
dual = np.load(f"{S}/torgo_dual/dual.npz")
keys = [k[:-2] for k in dual.files if k.endswith("|V")]
out_mel, out_w2v = {}, {}
for k in keys:
    V, P = dual[k + "|V"], dual[k + "|P"]
    m = mel[k].astype(np.float32)
    grid = 0.005 + 0.01 * np.arange(len(P))
    tm = frame_times(len(m))
    out_mel[k + "|V"] = np.stack([np.interp(grid, tm, m[:, f]) for f in range(m.shape[1])], 1).astype(np.float16)
    out_mel[k + "|P"] = P
    out_w2v[k] = V
for d, name, arr in [("torgo_dual_mel", "dual.npz", out_mel), ("torgo_w2v_hist", "plf.npz", out_w2v)]:
    os.makedirs(f"{S}/{d}", exist_ok=True)
    np.savez(f"{S}/{d}/{name}", **arr)
    for f in ["utts.csv", "fda.csv"]:
        shutil.copy(f"{S}/torgo_dual/{f}", f"{S}/{d}/{f}")
print("done", len(keys))
