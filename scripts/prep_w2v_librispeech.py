"""Cache frozen wav2vec2 (layer L) features + 20 ms phone labels for LibriSpeech.
One <out_dir>/<shard>.npz per audio parquet: feat (N,768) float16, lab (N,) int16."""
import argparse
import glob
import io
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plf.w2v import FrozenW2V, w2v_frame_times  # noqa: E402
from probe_w2v_layers import labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_glob", required=True)
    ap.add_argument("--align_parquet", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--layer", type=int, default=9)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    al = pd.read_parquet(a.align_parquet).set_index("identifier")
    enc = FrozenW2V(a.layer)
    for f in sorted(glob.glob(a.audio_glob)):
        out = os.path.join(a.out_dir, os.path.basename(f).replace(".parquet", ".npz"))
        if os.path.exists(out):
            continue
        t = pq.read_table(f, columns=["id", "audio"]).to_pydict()
        feats, labs, offs = [], [], [0]
        for uid, au in zip(t["id"], t["audio"]):
            if uid not in al.index:
                continue
            x, _ = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
            h = enc(x)
            r = al.loc[uid]
            feats.append(h)
            labs.append(labels(list(r.phones), np.asarray(r.start), np.asarray(r.end),
                               w2v_frame_times(len(h))).astype(np.int16))
            offs.append(offs[-1] + len(h))
        np.savez(out, feat=np.concatenate(feats), lab=np.concatenate(labs), offsets=np.array(offs))
        print(out, offs[-1], flush=True)


if __name__ == "__main__":
    main()
