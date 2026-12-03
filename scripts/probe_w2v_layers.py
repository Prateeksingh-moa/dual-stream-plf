"""Pick the frozen wav2vec2 layer: linear phone probe per layer on dev-clean
(train 300 utterances / test 100, disjoint speakers)."""
import io
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.phonology import map_phone  # noqa: E402
from plf.w2v import FrozenW2V, w2v_frame_times  # noqa: E402


def labels(ph, st, en, ts):
    ids = np.array([-100 if (i := map_phone(p)) is None else i for p in ph])
    k = np.searchsorted(st, ts, side="right") - 1
    lab = np.full(len(ts), -100)
    ok = (k >= 0) & (k < len(ids))
    ok[ok] &= ts[ok] < en[k[ok]]
    lab[ok] = ids[k[ok]]
    return lab


def main():
    audio, align = sys.argv[1], sys.argv[2]
    al = pd.read_parquet(align).set_index("identifier")
    t = pq.read_table(audio, columns=["id", "speaker_id", "audio"]).to_pydict()
    spk = np.array(t["speaker_id"]); uspk = np.unique(spk)
    rng = np.random.RandomState(0); rng.shuffle(uspk)
    test_spk = set(uspk[:8])
    enc = FrozenW2V(layer=0)
    feats = {"tr": [[] for _ in range(13)], "te": [[] for _ in range(13)]}
    labs = {"tr": [], "te": []}
    n = {"tr": 0, "te": 0}
    for uid, s, au in zip(t["id"], t["speaker_id"], t["audio"]):
        part = "te" if s in test_spk else "tr"
        if n[part] >= (100 if part == "te" else 300) or uid not in al.index:
            continue
        n[part] += 1
        x, _ = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
        hs = enc(x, all_layers=True)
        r = al.loc[uid]
        lab = labels(list(r.phones), np.asarray(r.start), np.asarray(r.end), w2v_frame_times(len(hs[0])))
        m = lab >= 0
        labs[part].append(lab[m])
        for l in range(13):
            feats[part][l].append(hs[l][m])
    ytr = torch.tensor(np.concatenate(labs["tr"])).cuda(); yte = torch.tensor(np.concatenate(labs["te"])).cuda()
    for l in range(13):
        Xtr = torch.tensor(np.concatenate(feats["tr"][l])).float().cuda()
        Xte = torch.tensor(np.concatenate(feats["te"][l])).float().cuda()
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        lin = torch.nn.Linear(768, 40).cuda()
        opt = torch.optim.Adam(lin.parameters(), 1e-3, weight_decay=1e-4)
        for _ in range(300):
            opt.zero_grad(); torch.nn.functional.cross_entropy(lin(Xtr), ytr).backward(); opt.step()
        acc = (lin(Xte).argmax(-1) == yte).float().mean().item()
        print(f"layer {l:2d}: linear phone-probe acc {acc:.3f}", flush=True)


if __name__ == "__main__":
    main()
