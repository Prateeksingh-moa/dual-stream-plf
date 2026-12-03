"""Train the segmental-stream PLF head on cached wav2vec2 layer-9 LibriSpeech frames.
The head is frame-wise (context comes from wav2vec2), so we train on shuffled frames.
Training shards are streamed (--buf shards at a time, shuffled within the buffer)
to stay inside the 30 GB job memory limit."""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.phonology import LANG  # noqa: E402
from plf.w2v_plf import W2VPLFHead  # noqa: E402


def load(files):
    X, Y = [], []
    for f in files:
        z = np.load(f)
        m = z["lab"] >= 0
        X.append(z["feat"][m]); Y.append(z["lab"][m])
    return torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(Y).astype(np.int64))


def n_frames(f):
    return int((np.load(f)["lab"] >= 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--dev_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--buf", type=int, default=3)
    ap.add_argument("--layer", type=int, default=9)
    ap.add_argument("--w2v", default="data/models/wav2vec2-base")
    a = ap.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tr_files = sorted(glob.glob(os.path.join(a.train_dir, "*.npz")))
    Xdv, Ydv = load(sorted(glob.glob(os.path.join(a.dev_dir, "*.npz"))))
    groups = lambda: [g for g in np.array_split(rng.permutation(tr_files), -(-len(tr_files) // a.buf))]  # noqa: E731
    g0 = groups()
    per_ep = sum(sum(n_frames(f) for f in g) // a.bs for g in g0)
    print("train shards", len(tr_files), "batches/epoch", per_ep, "dev frames", len(Ydv), flush=True)
    d_in = Xdv.shape[1]
    model = W2VPLFHead(d_in=d_in).cuda()
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    steps = a.epochs * per_ep
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    os.makedirs(a.out, exist_ok=True)
    log, best = [], -1
    for ep in range(a.epochs):
        model.train()
        run, nb = {}, 0
        for g in (g0 if ep == 0 else groups()):
            Xtr, Ytr = load(g)
            perm = torch.randperm(len(Ytr))
            for b in range(len(Ytr) // a.bs):
                if nb >= per_ep:
                    break
                idx = perm[b * a.bs:(b + 1) * a.bs]
                out = model(Xtr[idx].cuda().float())
                loss, parts = model.loss(out, Ytr[idx].cuda())
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                nb += 1
                for k, v in parts.items():
                    run[k] = run.get(k, 0) + v.item()
            del Xtr, Ytr
        model.eval(); corr = {"p1": 0, "p2": 0, "p3": 0}
        with torch.no_grad():
            for s in range(0, len(Ydv), 65536):
                o = model(Xdv[s:s + 65536].cuda().float()); y = Ydv[s:s + 65536].cuda()
                for k in corr:
                    corr[k] += (o[k].argmax(-1) == y).sum().item()
        rec = {"epoch": ep, **{f"loss_{k}": v / nb for k, v in run.items()},
               **{f"dev_acc_{k}": v / len(Ydv) for k, v in corr.items()}}
        print(json.dumps(rec), flush=True); log.append(rec)
        if rec["dev_acc_p1"] > best:
            best = rec["dev_acc_p1"]
            torch.save({"model": model.state_dict(), "layer": a.layer, "d_in": d_in, "w2v": a.w2v, "lang": LANG}, os.path.join(a.out, "best.pt"))
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
