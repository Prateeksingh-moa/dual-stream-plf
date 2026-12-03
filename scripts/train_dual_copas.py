"""Our dual-stream model (plf/dual.py) on COPAS with the paper's protocol (eval_copas.py):
5-fold speaker CV stratified by pathology group, repeated over --splits shuffles; scores
per speaker (mean over the speaker's TM sentences), so numbers are comparable with
Table II of Thienpondt et al. and with results/copas_*.json.

Changes vs. train_dual.py (TORGO): the binary dysarthria head becomes a 6-way pathology
head (cross-entropy); the impairment target is s = 1 - DIA/100, available for every
speaker (controls included), so all samples are InfoNCE anchors. Training schedule fixed
a priori (train_dual.py defaults); normalisation stats from the training fold only.
Runs on CPU if no GPU is available.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plf.dual import DualStream, fda_infonce  # noqa: E402
from train_dual import batchify  # noqa: E402

from plf.phonology import PLFS  # noqa: E402

SPEECH = PLFS.index("speech")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(feat_dir, frames="all"):
    utts = pd.read_csv(os.path.join(feat_dir, "utts.csv"), keep_default_na=False, dtype={"speaker": str})
    z = np.load(os.path.join(feat_dir, "dual.npz"))
    V, P = [], []
    for k in utts.key:
        kk = k.replace("/", "|")
        v, p = z[kk + "|V"].astype(np.float32), z[kk + "|P"].astype(np.float32)
        T = min(len(v), len(p)); v, p = v[:T], p[:T]
        if frames != "all":   # by the PLF 'speech' logit (nonspeech = recording-channel confound check)
            m = (v[:, SPEECH] > 0) == (frames == "speech")
            v, p = (v[m], p[m]) if m.sum() >= 10 else (v[:10] * 0, p[:10] * 0)
        V.append(v); P.append(p)
    return utts, V, P


def run_fold(tr, te, utts, V, P, y, s_t, a, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    spk = utts.speaker.values
    vcat = np.concatenate([V[i] for i in tr]); pcat = np.concatenate([P[i] for i in tr])
    vm, vs = vcat.mean(0), vcat.std(0) + 1e-5; pm, ps = pcat.mean(0), pcat.std(0) + 1e-5
    Vn = [(v - vm) / vs for v in V]; Pn = [(p - pm) / ps for p in P]
    counts = pd.Series(spk[tr]).value_counts()
    w = 1.0 / counts[spk[tr]].values; w = w / w.sum()
    yt, st = torch.tensor(y), torch.tensor(s_t, dtype=torch.float32)
    spk_id = torch.tensor(pd.factorize(spk)[0])
    model = DualStream(fusion=a.fusion)
    model.cls = nn.Linear(128, a.n_cls)          # 6-way pathology head
    model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    model.train()
    for _ in range(a.steps):
        idx = np.random.choice(tr, a.bs, p=w)
        v, p, m = batchify(Vn, Pn, idx, crop=a.crop)
        o = model(v.to(DEV), p.to(DEV), m.to(DEV))
        sb = st[idx].to(DEV)
        loss = Fn.cross_entropy(o["logit"], yt[idx].to(DEV)) + a.lam_dia * Fn.mse_loss(o["s_hat"], sb)
        if a.lam_nce > 0:
            loss = loss + a.lam_nce * fda_infonce(o["z"], sb, spk_id[idx].to(DEV))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
    model.eval()
    prob, shat = np.zeros((len(te), a.n_cls)), np.zeros(len(te))
    with torch.no_grad():
        for b in range(0, len(te), 32):
            idx = te[b:b + 32]
            v, p, m = batchify(Vn, Pn, idx)
            o = model(v.to(DEV), p.to(DEV), m.to(DEV))
            prob[b:b + len(idx)] = torch.softmax(o["logit"], -1).cpu().numpy()
            shat[b:b + len(idx)] = o["s_hat"].cpu().numpy()
    return prob, shat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fusion", default="gate", choices=["gate", "concat", "plf", "pros"])
    ap.add_argument("--lam_dia", type=float, default=1.0)
    ap.add_argument("--lam_nce", type=float, default=0.1)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--frames", default="all", choices=["all", "speech", "nonspeech"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--crop", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    utts, V, P = load(a.feat_dir, a.frames)
    classes = sorted(utts.group.unique()); a.n_cls = len(classes)
    y = utts.group.map({g: i for i, g in enumerate(classes)}).values
    s_t = 1 - utts.dia.values.astype(float) / 100
    spk_tab = utts.groupby("speaker", sort=False).first()
    spk_list = spk_tab.index.values
    strat = spk_tab.group.replace({"G": "V"}).values    # G has a single speaker
    print(f"{len(utts)} sentences, {len(spk_list)} speakers, classes {classes}, device {DEV}", flush=True)
    res = {"args": vars(a), "classes": classes, "splits": []}
    pred_rows = []
    for split in range(a.splits):
        t0 = time.time()
        prob, shat = np.zeros((len(utts), a.n_cls)), np.zeros(len(utts))
        for f, (trs, tes) in enumerate(StratifiedKFold(5, shuffle=True, random_state=split).split(spk_list, strat)):
            tr = np.where(utts.speaker.isin(spk_list[trs]))[0]; te = np.where(utts.speaker.isin(spk_list[tes]))[0]
            prob[te], shat[te] = run_fold(tr, te, utts, V, P, y, s_t, a, seed=split * 10 + f)
        d = pd.DataFrame(prob).assign(speaker=utts.speaker.values, dia_hat=(1 - shat) * 100).groupby("speaker", sort=False).mean()
        d = d.loc[spk_list]
        yc = spk_tab.group.map({g: i for i, g in enumerate(classes)}).values
        pc = d[list(range(a.n_cls))].values.argmax(1)
        dia, dh = spk_tab.dia.values.astype(float), d.dia_hat.values
        r = {"acc": float(accuracy_score(yc, pc)), "macro_f1": float(f1_score(yc, pc, average="macro")),
             "rmse": float(np.sqrt(np.mean((dh - dia) ** 2))), "mae": float(np.mean(np.abs(dh - dia))),
             "pearson": float(pearsonr(dia, dh)[0]), "spearman": float(spearmanr(dia, dh).correlation)}
        res["splits"].append(r)
        pred_rows += [{"system": "dual_" + a.fusion, "split": split, "speaker": k, "y_cls": classes[i], "p_cls": classes[j],
                       "y_dia": u, "p_dia": v} for k, i, j, u, v in zip(spk_list, yc, pc, dia, dh)]
        print(f"split {split} ({time.time() - t0:.0f}s) 6-way ACC={r['acc']:.3f} F1={r['macro_f1']:.3f} | "
              f"DIA RMSE={r['rmse']:.2f} r={r['pearson']:.3f}", flush=True)
    res["summary"] = {k: (float(np.mean([s[k] for s in res["splits"]])), float(np.std([s[k] for s in res["splits"]])))
                      for k in res["splits"][0]}
    s = res["summary"]
    print(f"MEAN 6-way ACC={s['acc'][0]:.3f}±{s['acc'][1]:.3f} F1={s['macro_f1'][0]:.3f} | "
          f"DIA RMSE={s['rmse'][0]:.2f}±{s['rmse'][1]:.2f} r={s['pearson'][0]:.3f}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    pd.DataFrame(pred_rows).to_csv(a.out.replace(".json", "_preds.csv"), index=False)


if __name__ == "__main__":
    main()
