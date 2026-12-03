"""Features + frame labels for the Dutch training data (manifest from prep_mls_nl.py,
alignments from align_nl.py). Run with PLF_LANG=nl.

  --kind w2v      frozen XLS-R-300M layer --layer, 20 ms frames, shards of --shard utts:
                  <out_dir>/<k>.npz feat (N,1024) f16, lab (N,) i16, offsets, utts
  --kind mel      the paper's 24-d log-Mel at 10 ms, one <out>.npz like prep_librispeech.py
  --kind relabel  rewrite the lab arrays of existing w2v shards from a new alignment
  --kind probe    linear phone probe per XLS-R layer (300 train / 100 held-out-speaker utts)
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plf.features import frame_times, logmel  # noqa: E402
from plf.phonology import LANG, P  # noqa: E402
from plf.w2v import FrozenW2V, w2v_frame_times  # noqa: E402
from probe_w2v_layers import labels  # noqa: E402

XLSR = "data/models/wav2vec2-xls-r-300m"
AL = {}


def lab_for(uid, ts):
    r = AL[uid]
    return labels(list(r[0]), r[1], r[2], ts).astype(np.int16)


def _mel(args):
    uid, path = args
    x, _ = sf.read(path, dtype="float32")
    m = logmel(x)
    return uid, m.astype(np.float16), lab_for(uid, frame_times(len(m)))


def main():
    assert LANG == "nl", "run with PLF_LANG=nl"
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["w2v", "mel", "relabel", "probe"], required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--align", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--shard", type=int, default=800)
    a = ap.parse_args()
    al = pd.read_parquet(a.align)
    for r in al.itertuples():
        AL[r.identifier] = (list(r.phones), np.asarray(r.start), np.asarray(r.end))
    man = pd.read_parquet(a.manifest)
    man = man[man.identifier.isin(AL)]

    if a.kind == "mel":
        with Pool(8) as pool:
            res = list(pool.imap(_mel, zip(man.identifier, man.path), chunksize=32))
        lab = np.concatenate([r[2] for r in res])
        np.savez(a.out, mel=np.concatenate([r[1] for r in res]), lab=lab,
                 offsets=np.cumsum([0] + [len(r[1]) for r in res]), utts=np.array([r[0] for r in res]))
        print("utts", len(res), "frames", len(lab), "ignored frac", float((lab < 0).mean()))
        return

    if a.kind == "relabel":
        for f in sorted(glob.glob(os.path.join(a.out, "*.npz"))):
            z = dict(np.load(f))
            keep = [i for i, u in enumerate(z["utts"]) if u in AL]
            labs = [lab_for(z["utts"][i], w2v_frame_times(z["offsets"][i + 1] - z["offsets"][i])) for i in keep]
            sl = [slice(z["offsets"][i], z["offsets"][i + 1]) for i in keep]
            np.savez(f, feat=np.concatenate([z["feat"][s] for s in sl]), lab=np.concatenate(labs),
                     offsets=np.cumsum([0] + [len(x) for x in labs]), utts=z["utts"][keep])
            print(f, len(keep), "/", len(z["utts"]), flush=True)
        return

    enc = FrozenW2V(a.layer, path=XLSR)
    if a.kind == "probe":
        spk = sorted(man.speaker.unique()); te_spk = set(spk[: max(1, len(spk) // 4)])
        sel = pd.concat([man[~man.speaker.isin(te_spk)].head(300), man[man.speaker.isin(te_spk)].head(100)])
        F, Y, part = None, [], []
        for r in sel.itertuples():
            x, _ = sf.read(r.path, dtype="float32")
            hs = enc(x, all_layers=True)
            lab = lab_for(r.identifier, w2v_frame_times(len(hs[0]))); m = lab >= 0
            F = [[] for _ in hs] if F is None else F
            for l, h in enumerate(hs):
                F[l].append(h[m])
            Y.append(lab[m]); part.append(np.full(m.sum(), r.speaker in te_spk))
        Y = torch.tensor(np.concatenate(Y).astype(np.int64)).cuda(); te = torch.tensor(np.concatenate(part)).cuda()
        for l in range(len(F)):
            X = torch.tensor(np.concatenate(F[l])).float().cuda()
            mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-5; X = (X - mu) / sd
            lin = torch.nn.Linear(X.shape[1], P).cuda(); opt = torch.optim.Adam(lin.parameters(), 1e-3, weight_decay=1e-4)
            for _ in range(300):
                loss = torch.nn.functional.cross_entropy(lin(X[~te]), Y[~te]); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                print(f"layer {l:2d} held-out-speaker frame acc {(lin(X[te]).argmax(-1) == Y[te]).float().mean().item():.3f}", flush=True)
        return

    os.makedirs(a.out, exist_ok=True)
    rows = list(man.itertuples())
    for k in range(0, len(rows), a.shard):
        out = os.path.join(a.out, f"{k // a.shard:04d}.npz")
        if os.path.exists(out):
            continue
        feats, labs, utts = [], [], []
        for r in rows[k:k + a.shard]:
            x, _ = sf.read(r.path, dtype="float32")
            h = enc(x)
            feats.append(h); labs.append(lab_for(r.identifier, w2v_frame_times(len(h)))); utts.append(r.identifier)
        np.savez(out, feat=np.concatenate(feats), lab=np.concatenate(labs),
                 offsets=np.cumsum([0] + [len(h) for h in feats]), utts=np.array(utts))
        print(out, sum(len(h) for h in feats), flush=True)


if __name__ == "__main__":
    main()
