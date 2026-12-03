"""Train the PLF model (paper Sec. II-A) on cached LibriSpeech features."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.model import PLFModel  # noqa: E402


class Crops:
    def __init__(self, path, crop):
        d = np.load(path)
        self.mel = torch.from_numpy(d["mel"].astype(np.float32))
        self.lab = torch.from_numpy(d["lab"].astype(np.int64))
        self.off = d["offsets"]
        self.crop = crop

    def __len__(self):
        return len(self.off) - 1

    def batch(self, idx):
        xs, ys = [], []
        for i in idx:
            s, e = self.off[i], self.off[i + 1]
            if e - s > self.crop:
                s = np.random.randint(s, e - self.crop + 1)
                e = s + self.crop
            x, y = self.mel[s:e], self.lab[s:e]
            pad = self.crop - len(x)
            xs.append(torch.nn.functional.pad(x, (0, 0, 0, pad)))
            ys.append(torch.nn.functional.pad(y, (0, pad), value=-100))
        return torch.stack(xs), torch.stack(ys)


@torch.no_grad()
def evaluate(model, data, dev, n=400):
    model.eval()
    correct = {"p1": 0, "p2": 0, "p3": 0}
    tot = 0
    for i in range(min(n, len(data))):
        s, e = data.off[i], data.off[i + 1]
        x = data.mel[s:e][None].to(dev)
        y = data.lab[s:e].to(dev)
        o = model(x)
        m = y >= 0
        tot += int(m.sum())
        for k in correct:
            correct[k] += int((o[k][0].argmax(-1)[m] == y[m]).sum())
    model.train()
    return {k: v / tot for k, v in correct.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--crop", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--E", type=float, default=4.0)
    ap.add_argument("--no_learnable", action="store_true")
    ap.add_argument("--no_direct", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    dev = "cuda"
    tr, dv = Crops(a.train, a.crop), Crops(a.dev, a.crop)
    print(f"train utts {len(tr)}, dev utts {len(dv)}", flush=True)
    model = PLFModel(E=a.E, use_learnable=not a.no_learnable, use_direct=not a.no_direct).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = len(tr) // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps_per_epoch, pct_start=0.05)
    os.makedirs(a.out, exist_ok=True)
    log, best = [], -1
    for ep in range(a.epochs):
        perm = np.random.permutation(len(tr))
        t0, run = time.time(), {}
        for b in range(steps_per_epoch):
            x, y = tr.batch(perm[b * a.bs:(b + 1) * a.bs])
            out = model(x.to(dev))
            loss, parts = model.loss(out, y.to(dev))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            for k, v in parts.items():
                run[k] = run.get(k, 0) + v.item()
        acc = evaluate(model, dv, dev)
        rec = {"epoch": ep, "time": round(time.time() - t0), **{f"loss_{k}": v / steps_per_epoch for k, v in run.items()},
               **{f"dev_acc_{k}": v for k, v in acc.items()}}
        print(json.dumps(rec), flush=True)
        log.append(rec)
        if acc["p1"] > best:
            best = acc["p1"]
            torch.save({"model": model.state_dict(), "args": vars(a)}, os.path.join(a.out, "best.pt"))
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
